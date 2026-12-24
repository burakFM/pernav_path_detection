"""Save and inspect frame plots with an interactive Plot 1."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


DEFAULT_VISIBLE_LAYERS = frozenset({
    "Segmented point cloud",
    "Excluded points",
    "Tractor front point (chassis rectangle)",
    "GNSS entrance point",
    "Chassis exclusion (frame pose)",
    "Rejected points",
    "Point-weighted common-heading fits",
    "First-fit inlier boundaries (common heading)",
    "Boundary start-side midpoint",
    "Segment starts passing density filter",
    "Boundary midpoints projected onto SOR",
    "SOV-spaced path entrances",
    "Selected entrance line",
})


def default_layer_visible(label):
    """Match the viewer's default layers even when frame-specific labels change."""
    return (
        label in DEFAULT_VISIBLE_LAYERS
        or label.endswith((" trajectory (validation)", " at cloud time"))
        or label.startswith((
            "Entrance-to-infinite-fit line: ",
            "EOR-angle SOR line (",
            "SOV rotation anchor (segment ",
            "Minimum entrance-point-to-",
            "Entrance-to-GNSS entrance: ",
            "Path entrances (segment ",
            "Selected entrance line",
            "SOR/fit crossing (segment ",
            "Fit-crossing path entrances (segment ",
            "GNSS entrance point",
        ))
    )


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def adjacent_fitted_segments(result, entrance_xy):
    """Find consecutive fitted segments bracketing the entrance on the SOR line."""
    sor = result["final_start_line_fit"]
    if sor is None:
        return [], None, "Final SOR line unavailable."
    direction = np.asarray(sor["line_xy"][1] - sor["line_xy"][0], dtype=float)
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("Final SOR direction must be finite and nonzero.")
    direction /= length
    origin = np.asarray(entrance_xy, dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("Selected entrance must have finite XY coordinates.")

    positions = []
    for index, fit in enumerate(result["common_fits"][:result["fit_count"]]):
        if fit is None:
            continue
        line = np.asarray(fit["line_xy"], dtype=float)
        row_direction = np.asarray(fit["direction"], dtype=float)
        if line.shape != (2, 2) or row_direction.shape != (2,) or not (
            np.isfinite(line).all() and np.isfinite(row_direction).all()
        ):
            raise ValueError(f"Segment {index} has invalid fit geometry.")
        denominator = _cross(direction, row_direction)
        if abs(denominator) <= 1e-8:
            continue
        offset = _cross(line[0] - origin, row_direction) / denominator
        if abs(offset) <= 1e-8:
            return [], None, f"Entrance coincides with fitted segment {index}; neighbors are ambiguous."
        positions.append((float(offset), index))
    before = [item for item in positions if item[0] < 0]
    after = [item for item in positions if item[0] > 0]
    if not before or not after:
        return [], None, "Fitted segments are not available on both sides of the entrance."
    first, second = max(before), min(after)
    if abs(first[1] - second[1]) != 1:
        return [], None, "The bracketing fitted segments are not consecutive; an intervening fit is unavailable."
    line = origin + np.array([first[0] - 1, second[0] + 1])[:, None] * direction
    return [first[1], second[1]], line, ""


def save_entrance_inspection(output_path, timestamp, result, entrance_validation,
                             selected_trajectory, boundary_lines=None,
                             boundary_midpoints=None, projected_midpoints=None):
    """Write compact numeric frame data that can be reopened without the bag."""
    empty_points = np.empty((0, 2), dtype=float)
    entrance_line = (empty_points if entrance_validation is None else
                     np.asarray(entrance_validation["entrance_line_xy"], dtype=float))
    if entrance_validation is None:
        indices, sor_line, status = [], None, "Selected entrance unavailable."
    else:
        indices, sor_line, status = adjacent_fitted_segments(result, entrance_line[0])
    trajectory = (empty_points if selected_trajectory is None else
                  np.asarray(selected_trajectory["points_xy"], dtype=float))
    data = {
        "timestamp_seconds": np.asarray(float(timestamp)),
        "segment_indices": np.asarray(indices, dtype=int),
        "status": np.asarray(status),
        "entrance_line": entrance_line,
        "sor_line": empty_points if sor_line is None else sor_line,
        "trajectory": trajectory,
    }
    starts = {index: point[:2] for index, point, _, _ in result["segment_starts"]}
    boundary_lines = {} if boundary_lines is None else boundary_lines
    boundary_midpoints = {} if boundary_midpoints is None else boundary_midpoints
    projected_midpoints = {} if projected_midpoints is None else projected_midpoints
    for index in indices:
        segment = result["segments"][index]
        individual = result["individual_fits"][index]
        common = result["common_fits"][index]
        mask = np.ones(len(segment), dtype=bool) if individual is None else individual["inlier_mask"]
        prefix = f"segment_{index}_"
        data[prefix + "inliers"] = segment[mask, :2]
        data[prefix + "outliers"] = segment[~mask, :2]
        data[prefix + "individual_fit"] = empty_points if individual is None else individual["line_xy"]
        data[prefix + "common_fit"] = common["line_xy"]
        data[prefix + "start"] = np.asarray(starts.get(index, empty_points)).reshape(-1, 2)
        data[prefix + "boundaries"] = np.asarray(
            boundary_lines.get(index, np.empty((0, 2, 2)))
        ).reshape(-1, 2, 2)
        data[prefix + "midpoint"] = np.asarray(
            boundary_midpoints.get(index, empty_points)
        ).reshape(-1, 2)
        data[prefix + "projected_midpoint"] = np.asarray(
            projected_midpoints.get(index, empty_points)
        ).reshape(-1, 2)
    np.savez_compressed(output_path, **data)
    return status


def plot_entrance_inspection(data, figure=None):
    """Create an equal-scale Matplotlib view with selectable detection layers."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import CheckButtons

    if figure is None:
        figure = plt.figure(figsize=(13, 8))
    axes = figure.subplots()
    figure.subplots_adjust(left=0.08, right=0.73, bottom=0.09, top=0.92)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("World X [m]")
    axes.set_ylabel("World Y [m]")
    axes.grid(True, alpha=0.25)
    indices = data["segment_indices"]
    names = ", ".join(str(index) for index in indices) if len(indices) else "unavailable"
    axes.set_title(f"Frame {float(data['timestamp_seconds']):g} s | segments {names}")
    layers = {}

    def add(label, artist):
        layers.setdefault(label, []).append(artist)

    for index, color in zip(indices, ("deepskyblue", "lightgreen")):
        prefix = f"segment_{index}_"
        points, outliers = data[prefix + "inliers"], data[prefix + "outliers"]
        if len(points):
            add(f"Segment {index} points", axes.scatter(
                points[:, 0], points[:, 1], s=5, color=color, alpha=0.7,
                linewidths=0, rasterized=True, zorder=1,
            ))
        if len(outliers):
            add("First-fit outliers", axes.scatter(
                outliers[:, 0], outliers[:, 1], s=8, color="red", linewidths=0, zorder=2,
            ))
        for key, label, line_color, style in (
            ("individual_fit", "First RANSAC fits", "red", "--"),
            ("common_fit", "Common-heading fits", "yellow", "-"),
        ):
            line = data[prefix + key]
            if len(line):
                artist, = axes.plot(line[:, 0], line[:, 1], color=line_color,
                                    linestyle=style, linewidth=2, zorder=4)
                add(label, artist)
        start = data[prefix + "start"]
        if len(start):
            add("Segment starts", axes.scatter(start[:, 0], start[:, 1], marker="P",
                s=85, color="lime", edgecolors="black", zorder=6))
            add("Segment starts", axes.annotate(str(index), start[0], xytext=(5, 5),
                textcoords="offset points", color="lime", zorder=7))
        for line in data[prefix + "boundaries"]:
            artist, = axes.plot(line[:, 0], line[:, 1], color="violet",
                                linestyle="--", linewidth=1.5, zorder=5)
            add("Inlier boundaries", artist)
        midpoint = data[prefix + "midpoint"]
        projected = data[prefix + "projected_midpoint"]
        if len(midpoint):
            add("Boundary midpoints", axes.scatter(midpoint[:, 0], midpoint[:, 1],
                s=65, color="deepskyblue", edgecolors="black", zorder=7))
            add("Boundary midpoints", axes.annotate(f"M{index}", midpoint[0],
                xytext=(5, -12), textcoords="offset points", color="deepskyblue", zorder=7))
        if len(projected):
            add("Projected midpoints", axes.scatter(projected[:, 0], projected[:, 1],
                marker="X", s=65, color="orange", edgecolors="black", zorder=8))
            add("Projected midpoints", axes.annotate(f"P{index}", projected[0],
                xytext=(5, 5), textcoords="offset points", color="orange", zorder=8))
            if len(midpoint):
                connector, = axes.plot([midpoint[0, 0], projected[0, 0]],
                                       [midpoint[0, 1], projected[0, 1]],
                                       color="orange", linestyle=":", zorder=7)
                add("Projected midpoints", connector)

    for key, label, color, style in (
        ("sor_line", "Final SOR line", "white", "-."),
        ("entrance_line", "Selected entrance", "deepskyblue", "-"),
        ("trajectory", "Into-row trajectory", "springgreen", "-"),
    ):
        line = data[key]
        if len(line):
            artist, = axes.plot(line[:, 0], line[:, 1], color=color, linestyle=style,
                                linewidth=2, zorder=5)
            add(label, artist)
            if key == "entrance_line":
                add(label, axes.scatter(line[0, 0], line[0, 1], marker="D", s=75,
                                        color=color, edgecolors="black", zorder=8))
    status = str(data["status"])
    if status:
        axes.text(0.5, 0.5, status, transform=axes.transAxes, ha="center", va="center",
                  wrap=True, bbox={"facecolor": "black", "alpha": 0.8})
    axes.margins(0.08)
    controls_axes = figure.add_axes([0.75, 0.12, 0.24, 0.75])
    controls_axes.set_title("Layers", fontsize=11)
    controls = CheckButtons(
        controls_axes, list(layers), [True] * len(layers),
        frame_props={"edgecolor": "white"},
        check_props={"color": "lime"},
    )

    def toggle(label):
        visible = not layers[label][0].get_visible()
        for artist in layers[label]:
            artist.set_visible(visible)
        figure.canvas.draw_idle()

    def zoom(event):
        if event.inaxes is not axes or event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        for center, limits, setter in (
            (event.xdata, axes.get_xlim(), axes.set_xlim),
            (event.ydata, axes.get_ylim(), axes.set_ylim),
        ):
            setter(*(center + (limit - center) * factor for limit in limits))
        figure.canvas.draw_idle()

    controls.on_clicked(toggle)
    figure.canvas.mpl_connect("scroll_event", zoom)
    return figure, axes, controls


def save_frame_inspection(output_path, figure, axes, layers, other_axes, *, adjacent_distances=None):
    """Save Plot 1 artists, adjacent distances, and static images of the other plots."""
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.text import Annotation, Text

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels = np.asarray(figure.canvas.buffer_rgba())
    height, width = pixels.shape[:2]
    data = {}
    metadata = {
        "version": 2, "title": axes.get_title(), "xlabel": axes.get_xlabel(),
        "ylabel": axes.get_ylabel(), "xlim": axes.get_xlim(), "ylim": axes.get_ylim(),
        "layers": [],
    }
    if adjacent_distances is not None:
        if not isinstance(adjacent_distances, str):
            raise TypeError("Adjacent distances must be text.")
        metadata["adjacent_distances"] = adjacent_distances

    def store(value):
        key = f"array_{len(data)}"
        data[key] = np.asarray(np.ma.filled(value, np.nan))
        return key

    for label, artists in layers.items():
        group = {"label": label, "artists": []}
        for artist in artists:
            common = {"zorder": artist.get_zorder(), "visible": artist.get_visible()}
            if isinstance(artist, Line2D):
                marker = artist.get_marker()
                if marker not in (None, "None", "", " ", "o", ".", "+", "x", "s", "D", "P", "X", "*"):
                    raise ValueError(f"Unsupported Plot 1 line marker: {marker!r}")
                item = {
                    "type": "line", "x": store(artist.get_xdata()), "y": store(artist.get_ydata()),
                    "color": to_rgba(artist.get_color(), artist.get_alpha()),
                    "style": artist.get_linestyle(), "width": artist.get_linewidth(),
                    "marker": marker, "marker_size": artist.get_markersize(),
                    "marker_face": to_rgba(artist.get_markerfacecolor(), artist.get_alpha()),
                    "marker_edge": to_rgba(artist.get_markeredgecolor(), artist.get_alpha()),
                    "marker_edge_width": artist.get_markeredgewidth(),
                }
            elif isinstance(artist, PathCollection):
                paths = artist.get_paths()
                if len(paths) != 1:
                    raise ValueError(f"Unsupported Plot 1 scatter paths in layer {label!r}.")
                path = paths[0]
                item = {
                    "type": "scatter", "offsets": store(artist.get_offsets()),
                    "sizes": store(artist.get_sizes()), "vertices": store(path.vertices),
                    "codes": None if path.codes is None else store(path.codes),
                    "facecolors": store(artist.get_facecolors()),
                    "edgecolors": store(artist.get_edgecolors()),
                    "linewidths": store(artist.get_linewidths()),
                }
            elif isinstance(artist, Annotation):
                if artist.xycoords != "data":
                    raise ValueError(f"Unsupported Plot 1 annotation in layer {label!r}.")
                if artist.arrow_patch is None and artist.anncoords == "offset points":
                    arrowprops = None
                elif artist.arrow_patch is not None and artist.anncoords == "data":
                    props = artist.arrowprops
                    if set(props) != {"arrowstyle", "color", "linestyle"}:
                        raise ValueError(f"Unsupported Plot 1 arrow properties in layer {label!r}.")
                    arrowprops = {
                        "arrowstyle": props["arrowstyle"], "color": to_rgba(props["color"]),
                        "linestyle": props["linestyle"],
                    }
                else:
                    raise ValueError(f"Unsupported Plot 1 annotation in layer {label!r}.")
                item = {
                    "type": "annotation", "text": artist.get_text(), "xy": list(artist.xy),
                    "position": list(artist.get_position()), "color": to_rgba(artist.get_color()),
                    "fontsize": artist.get_fontsize(), "arrowprops": arrowprops,
                }
            elif isinstance(artist, Text):
                if artist.get_transform() != axes.transAxes:
                    raise ValueError(f"Unsupported Plot 1 text coordinates in layer {label!r}.")
                item = {
                    "type": "text", "text": artist.get_text(), "position": list(artist.get_position()),
                    "color": to_rgba(artist.get_color()), "fontsize": artist.get_fontsize(),
                    "verticalalignment": artist.get_verticalalignment(),
                    "bbox": artist.get_bbox_patch() is not None,
                }
            else:
                raise ValueError(f"Unsupported Plot 1 artist {type(artist).__name__} in layer {label!r}.")
            group["artists"].append({**common, **item})
        metadata["layers"].append(group)

    for name, panel in other_axes.items():
        if panel is None:
            data[name] = np.empty((0, 0, 4), dtype=np.uint8)
            continue
        bounds = panel.get_tightbbox(renderer)
        if bounds is None:
            raise ValueError(f"Cannot determine bounds of {name}.")
        x0 = max(0, int(np.floor(bounds.x0 - 4)))
        x1 = min(width, int(np.ceil(bounds.x1 + 4)))
        y0 = max(0, int(np.floor(bounds.y0 - 4)))
        y1 = min(height, int(np.ceil(bounds.y1 + 4)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Empty bounds for {name}.")
        data[name] = pixels[height - y1:height - y0, x0:x1].copy()
    data["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(output_path, **data)


def plot_frame_inspection(data, figure=None):
    """Recreate Plot 1 as data and show static images of Plots 2–5."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection
    from matplotlib.path import Path as MarkerPath
    from matplotlib.transforms import IdentityTransform

    metadata = json.loads(str(data["metadata"]))
    if metadata["version"] != 2:
        raise ValueError(f"Unsupported frame inspection version: {metadata['version']}")
    if figure is None:
        figure = plt.figure(figsize=(24, 13))
    grid = figure.add_gridspec(3, 3, left=0.065, right=0.985, top=0.95, bottom=0.06,
                               width_ratios=(1.6, 0.8, 1.2), height_ratios=(1.1, 1.25, 1.25),
                               wspace=0.12, hspace=0.14)
    axes = figure.add_subplot(grid[:, 0])
    axes.set_title(metadata["title"], fontsize=9)
    axes.set_xlabel(metadata["xlabel"])
    axes.set_ylabel(metadata["ylabel"])
    axes.set_aspect("equal", adjustable="box")
    axes.grid(True, alpha=0.25)
    layers = {}
    for group in metadata["layers"]:
        artists = []
        for item in group["artists"]:
            kind = item["type"]
            if kind == "line":
                artist, = axes.plot(
                    data[item["x"]], data[item["y"]], color=item["color"],
                    linestyle=item["style"], linewidth=item["width"], marker=item["marker"],
                    markersize=item["marker_size"], markerfacecolor=item["marker_face"],
                    markeredgecolor=item["marker_edge"], markeredgewidth=item["marker_edge_width"],
                    zorder=item["zorder"],
                )
            elif kind == "scatter":
                codes = None if item["codes"] is None else data[item["codes"]]
                path = MarkerPath(data[item["vertices"]], codes)
                artist = PathCollection(
                    [path], sizes=data[item["sizes"]], offsets=data[item["offsets"]],
                    transOffset=axes.transData, facecolors=data[item["facecolors"]],
                    edgecolors=data[item["edgecolors"]], linewidths=data[item["linewidths"]],
                    zorder=item["zorder"],
                )
                artist.set_transform(IdentityTransform())
                axes.add_collection(artist)
            elif kind == "annotation":
                arrowprops = item.get("arrowprops")
                artist = axes.annotate(
                    item["text"], item["xy"], xytext=item["position"],
                    textcoords="data" if arrowprops is not None else "offset points",
                    arrowprops=arrowprops,
                    color=item["color"], fontsize=item["fontsize"], zorder=item["zorder"],
                )
            elif kind == "text":
                artist = axes.text(
                    *item["position"], item["text"], transform=axes.transAxes,
                    color=item["color"], fontsize=item["fontsize"],
                    va=item["verticalalignment"], zorder=item["zorder"],
                    bbox={"facecolor": "black", "alpha": 0.7} if item["bbox"] else None,
                )
            else:
                raise ValueError(f"Unsupported saved Plot 1 artist: {kind}")
            artist.set_visible(item["visible"])
            artists.append(artist)
        layers[group["label"]] = artists
    axes.set_xlim(metadata["xlim"])
    axes.set_ylim(metadata["ylim"])

    for name, position in (("plot2", grid[0, 1]), ("plot3", grid[0, 2]),
                           ("plot4", grid[1, 1:]), ("plot5", grid[2, 1:])):
        panel = figure.add_subplot(position)
        panel.set_axis_off()
        if data[name].size:
            panel.imshow(data[name])
        else:
            panel.text(0.5, 0.5, "Plot 2 disabled", transform=panel.transAxes,
                       ha="center", va="center")

    def zoom(event):
        if event.inaxes is not axes or event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        for center, limits, setter in (
            (event.xdata, axes.get_xlim(), axes.set_xlim),
            (event.ydata, axes.get_ylim(), axes.set_ylim),
        ):
            setter(*(center + (limit - center) * factor for limit in limits))
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("scroll_event", zoom)
    return figure, axes, layers


class FrameViewer:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.frame = None
        self.figure = None
        self.axes = None
        self.toolbar = None
        self.controls = None
        self.layers = None
        self.layers_window = None
        self.adjacent_distances = None
        self.distances_window = None
        self.last_directory = Path.cwd()
        self.current_path = None
        self.frame_paths = []
        self.measure_var = tk.BooleanVar(root, value=False)
        self.measurement_points = []
        self.measurement_artists = []
        self.status = tk.StringVar(root, value="Open a folder or frame to begin.")
        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Viewer.TFrame", background="#f1f5f9")
        style.configure("Sidebar.TFrame", background="#182334")
        style.configure("Sidebar.TLabel", background="#182334", foreground="#dbe6f5")
        style.configure("SidebarTitle.TLabel", background="#182334", foreground="#ffffff",
                        font=("TkDefaultFont", 12, "bold"))
        style.configure("ViewerTitle.TLabel", background="#f1f5f9", foreground="#14263d",
                        font=("TkDefaultFont", 13, "bold"))
        style.configure("ViewerSub.TLabel", background="#f1f5f9", foreground="#52677f")
        style.configure("Accent.TButton", padding=(10, 7), background="#2563b6",
                        foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#347bd2")])
        style.configure("Viewer.TButton", padding=(8, 4))
        root.title("Pernav frame viewer")
        root.geometry("1440x850")
        menu = tk.Menu(root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open...", accelerator="Ctrl+O", command=self.open_file)
        file_menu.add_command(label="Open Folder...", command=self.open_folder)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=root.destroy)
        menu.add_cascade(label="File", menu=file_menu)
        root.config(menu=menu)
        root.bind("<Control-o>", lambda event: self.open_file())
        sidebar = ttk.Frame(root, padding=10, style="Sidebar.TFrame")
        sidebar.pack(side="left", fill="y")
        ttk.Label(sidebar, text="FRAMES", style="SidebarTitle.TLabel").pack(anchor="w", pady=(0, 10))
        ttk.Button(sidebar, text="Open Folder...", command=self.open_folder,
                   style="Accent.TButton").pack(fill="x")
        self.folder_label = ttk.Label(sidebar, text="No folder selected", wraplength=170,
                                      style="Sidebar.TLabel")
        self.folder_label.pack(fill="x", pady=(12, 6))
        list_frame = ttk.Frame(sidebar, style="Sidebar.TFrame")
        list_frame.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.file_list = tk.Listbox(list_frame, width=22, exportselection=False,
                                    yscrollcommand=scrollbar.set, relief="flat", borderwidth=0,
                                    highlightthickness=0, activestyle="none",
                                    background="#223149", foreground="#e7eef9",
                                    selectbackground="#3978c6", selectforeground="#ffffff",
                                    font=("TkDefaultFont", 10))
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.file_list.yview)
        self.file_list.bind("<<ListboxSelect>>", self.select_frame)
        self.content = ttk.Frame(root, style="Viewer.TFrame")
        self.content.pack(side="left", fill="both", expand=True)
        header = ttk.Frame(self.content, padding=(14, 10), style="Viewer.TFrame")
        header.pack(side="top", fill="x")
        self.frame_heading = ttk.Label(header, text="Frame inspector", style="ViewerTitle.TLabel")
        self.frame_heading.pack(anchor="w")
        ttk.Label(header, text="Plot 1: scroll to zoom  |  Use the toolbar to pan or measure",
                  style="ViewerSub.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Label(self.content, textvariable=self.status, padding=(14, 6),
                  style="ViewerSub.TLabel").pack(side="bottom", fill="x")
        self.plot_area = ttk.Frame(self.content, style="Viewer.TFrame")
        self.plot_area.pack(fill="both", expand=True)
        self.placeholder = ttk.Label(
            self.plot_area, text="Choose a folder or select File > Open to view a saved frame (.npz).",
            style="ViewerSub.TLabel",
        )
        self.placeholder.pack(expand=True)

    def open_folder(self):
        from tkinter import filedialog, messagebox

        selected = filedialog.askdirectory(
            parent=self.root, title="Open saved frames folder",
            initialdir=str(self.last_directory), mustexist=True,
        )
        if not selected:
            return
        folder = Path(selected).resolve()

        def sort_key(path):
            name = path.stem
            if re.fullmatch(r"[+-]?\d+(?:_\d+)?", name):
                return (0, Decimal(name.replace("_", ".")), path.name)
            return (1, Decimal(0), path.name.casefold(), path.name)

        try:
            paths = sorted(
                (path for path in folder.iterdir()
                 if path.is_file() and path.suffix.lower() == ".npz"),
                key=sort_key,
            )
        except OSError as error:
            messagebox.showerror("Could not open folder", f"{folder}\n\n{error}", parent=self.root)
            return
        self.last_directory = folder
        self.frame_paths = paths
        self.file_list.delete(0, "end")
        for path in paths:
            self.file_list.insert("end", path.name)
        self.folder_label.config(text=folder.name if paths else f"{folder.name}\nNo .npz files")
        if self.current_path in paths:
            self.sync_file_selection()
        elif paths:
            self.open_path(paths[0])

    def sync_file_selection(self):
        self.file_list.selection_clear(0, "end")
        if self.current_path in self.frame_paths:
            index = self.frame_paths.index(self.current_path)
            self.file_list.selection_set(index)
            self.file_list.activate(index)
            self.file_list.see(index)

    def select_frame(self, event):
        selection = self.file_list.curselection()
        if selection:
            path = self.frame_paths[selection[0]]
            if path != self.current_path:
                self.open_path(path)
            self.sync_file_selection()

    def open_file(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            parent=self.root, title="Open saved frame",
            initialdir=str(self.last_directory),
            filetypes=[("Saved frames", "*.npz"), ("All files", "*")],
        )
        if path:
            self.open_path(path)

    def open_path(self, path):
        from tkinter import messagebox, ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.colors import to_hex
        from matplotlib.figure import Figure

        path = Path(path)
        path = path.parent.resolve() / path.name
        panel = ttk.Frame(self.plot_area)
        figure = Figure(figsize=(24, 13))
        canvas = FigureCanvasTkAgg(figure, master=panel)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.configure(background=to_hex(figure.get_facecolor()))
        success = False
        try:
            with np.load(path, allow_pickle=False) as data:
                if "metadata" in data:
                    _, axes, layers = plot_frame_inspection(data, figure=figure)
                    for label, artists in layers.items():
                        for artist in artists:
                            artist.set_visible(default_layer_visible(label))
                    adjacent_distances = json.loads(str(data["metadata"])).get("adjacent_distances")
                    if adjacent_distances is not None and not isinstance(adjacent_distances, str):
                        raise ValueError("Saved adjacent distances must be text.")
                    controls = None
                else:
                    _, axes, controls = plot_entrance_inspection(data, figure=figure)
                    layers = None
                    adjacent_distances = None
            toolbar = NavigationToolbar2Tk(canvas, panel, pack_toolbar=False)
            toolbar.update()
            if layers is not None:
                ttk.Button(toolbar, text="Layers...", command=self.show_layers,
                           style="Viewer.TButton").pack(side="right", padx=4)
                ttk.Button(toolbar, text="Distances...", command=self.show_distances,
                           style="Viewer.TButton").pack(side="right", padx=4)
            ttk.Button(toolbar, text="Clear", command=self.clear_measurement,
                       style="Viewer.TButton").pack(side="right", padx=4)
            ttk.Checkbutton(toolbar, text="Measure XY", variable=self.measure_var,
                            command=self.toggle_measurement).pack(side="right", padx=4)
            toolbar.pack(side="bottom", fill="x")
            canvas_widget.pack(side="top", fill="both", expand=True)
            # The canvas draws once, at its final size, when Tk first lays it out.
            success = True
        except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, BadZipFile) as error:
            messagebox.showerror("Could not open frame", f"{path}\n\n{error}", parent=self.root)
        finally:
            if not success:
                panel.destroy()
        if not success:
            return
        self.root.update_idletasks()
        if self.layers_window is not None:
            self.layers_window.destroy()
            self.layers_window = None
        if self.distances_window is not None:
            self.distances_window.destroy()
            self.distances_window = None
        if self.frame is not None:
            self.frame.destroy()
        else:
            self.placeholder.destroy()
        self.frame = panel
        self.figure = figure
        self.axes = axes
        self.toolbar = toolbar
        self.controls = controls
        self.layers = layers
        self.adjacent_distances = adjacent_distances
        self.current_path = path
        self.last_directory = path.parent
        self.measure_var.set(False)
        self.measurement_points = []
        self.measurement_artists = []
        self.status.set("Ready. Select Measure XY, then click two points in Plot 1.")
        self.frame_heading.config(text=f"Frame  |  {path.name}")
        self.root.title(f"Pernav frame viewer - {path.name}")
        panel.pack(fill="both", expand=True)
        canvas.mpl_connect("button_press_event", self.measure_click)
        self.sync_file_selection()

    def toggle_measurement(self):
        if self.measure_var.get():
            if self.toolbar.mode.name == "PAN":
                self.toolbar.pan()
            elif self.toolbar.mode.name == "ZOOM":
                self.toolbar.zoom()
            self.status.set("Measure XY: click the first point in Plot 1.")
        else:
            self.status.set("Measurement off. Select Measure XY to measure in Plot 1.")

    def clear_measurement(self):
        for artist in self.measurement_artists:
            artist.remove()
        self.measurement_artists = []
        self.measurement_points = []
        if self.figure is not None:
            self.figure.canvas.draw_idle()
        self.status.set(
            "Measure XY: click the first point in Plot 1."
            if self.measure_var.get() else "Measurement cleared."
        )

    def measure_click(self, event):
        if not self.measure_var.get():
            return
        if self.toolbar.mode:
            self.status.set("Turn off pan or zoom to measure in Plot 1.")
            return
        if (event.button != 1
                or event.inaxes is not self.axes or event.xdata is None or event.ydata is None
                or not np.isfinite([event.xdata, event.ydata]).all()):
            return
        if len(self.measurement_points) == 2:
            self.clear_measurement()
        point = np.array([event.xdata, event.ydata])
        self.measurement_points.append(point)
        marker, = self.axes.plot(
            [point[0]], [point[1]], marker="o", markersize=7, markerfacecolor="#00e5ff",
            markeredgecolor="black", linestyle="none", zorder=30,
        )
        self.measurement_artists.append(marker)
        if len(self.measurement_points) == 1:
            self.status.set("Measure XY: click the second point in Plot 1.")
        else:
            first, second = self.measurement_points
            delta = second - first
            distance = float(np.linalg.norm(delta))
            line, = self.axes.plot([first[0], second[0]], [first[1], second[1]],
                                   color="#00e5ff", linewidth=2, zorder=29)
            label = self.axes.annotate(
                f"{distance:.3f} m", xy=(first + second) / 2, xytext=(6, 6),
                textcoords="offset points", color="white", fontsize=10, zorder=31,
                bbox={"facecolor": "#182334", "edgecolor": "#00e5ff", "alpha": 0.9},
            )
            self.measurement_artists.extend((line, label))
            self.status.set(
                f"XY distance: {distance:.3f} m  |  dX: {delta[0]:+.3f} m"
                f"  |  dY: {delta[1]:+.3f} m  |  Click again to start a new measurement."
            )
        self.figure.canvas.draw_idle()

    def show_layers(self):
        import tkinter as tk
        from tkinter import ttk

        if self.layers is None:
            return
        if self.layers_window is not None and self.layers_window.winfo_exists():
            self.layers_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Plot 1 layers")
        window.geometry("560x650")
        scroll = ttk.Scrollbar(window, orient="vertical")
        scroll.pack(side="right", fill="y")
        canvas = tk.Canvas(window, highlightthickness=0, yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.config(command=canvas.yview)
        items = ttk.Frame(canvas, padding=8)
        canvas.create_window((0, 0), window=items, anchor="nw")
        items.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))

        def scroll_wheel(event):
            step = -1 if event.num == 4 or event.delta > 0 else 1
            canvas.yview_scroll(step * 3, "units")
            return "break"

        def bind_scroll(widget):
            widget.bind("<MouseWheel>", scroll_wheel)
            widget.bind("<Button-4>", scroll_wheel)
            widget.bind("<Button-5>", scroll_wheel)

        bind_scroll(canvas)
        bind_scroll(items)
        self.layer_variables = []
        for label, artists in self.layers.items():
            visible = tk.BooleanVar(window, value=artists[0].get_visible())
            self.layer_variables.append(visible)

            def toggle(group=artists, state=visible):
                for artist in group:
                    artist.set_visible(state.get())
                self.figure.canvas.draw_idle()

            checkbox = ttk.Checkbutton(items, text=label, variable=visible, command=toggle)
            checkbox.pack(anchor="w", fill="x", pady=2)
            bind_scroll(checkbox)
        self.layers_window = window

    def show_distances(self):
        import tkinter as tk
        from tkinter import ttk

        if self.distances_window is not None and self.distances_window.winfo_exists():
            self.distances_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Adjacent distances")
        window.geometry("640x500")
        scrollbar = ttk.Scrollbar(window, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        text = tk.Text(window, wrap="none", font="TkFixedFont", yscrollcommand=scrollbar.set)
        text.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=text.yview)
        text.insert("1.0", self.adjacent_distances if self.adjacent_distances is not None else (
            "Adjacent distances were not saved in this frame.\n"
            "Regenerate the inspection file to include them."
        ))
        text.config(state="disabled")
        self.distances_window = window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, nargs="?", help="Optional saved entrance_inspection/*.npz frame")
    args = parser.parse_args()
    import tkinter as tk
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    root = tk.Tk()
    viewer = FrameViewer(root)
    if args.frame is not None:
        viewer.open_path(args.frame)
    root.mainloop()


if __name__ == "__main__":
    main()
