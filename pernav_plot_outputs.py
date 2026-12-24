import csv
from decimal import Decimal, InvalidOperation
import html
from io import StringIO
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def signed_entrance_plot_distances(entrance_validation, selected_trajectory, fit_distance):
    """Sign existing distance magnitudes by the entrance's side of the into-row trajectory."""
    if entrance_validation is None or selected_trajectory is None:
        return None, None
    points = np.asarray(selected_trajectory["points_xy"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Selected trajectory must contain finite XY coordinates.")
    if len(points) < 2:
        return None, None
    tangent = points[1] - points[0]
    overall = points[-1] - points[0]
    entrance = np.asarray(entrance_validation["entrance_line_xy"][0], dtype=float)

    def signed_distance(closest, magnitude, direction):
        direction = np.asarray(direction, dtype=float)
        closest = np.asarray(closest, dtype=float)
        magnitude = float(magnitude)
        if (entrance.shape != (2,) or closest.shape != (2,) or direction.shape != (2,)
                or not np.isfinite(entrance).all() or not np.isfinite(closest).all()
                or not np.isfinite(direction).all() or not np.isfinite(magnitude) or magnitude < 0):
            raise ValueError("Signed entrance distance requires finite XY geometry and nonnegative distance.")
        norm = np.linalg.norm(direction)
        if norm <= 1e-8:
            return None
        if magnitude <= 1e-10:
            return 0.0
        displacement = entrance - closest
        side = (direction[0] * displacement[1] - direction[1] * displacement[0]) / norm
        if abs(side) <= 1e-12:
            return None
        return float(np.copysign(magnitude, side))

    match = entrance_validation.get("gnss_entrance_match") or entrance_validation["trajectory_start_match"]
    magnitude = entrance_validation.get(
        "entrance_to_gnss_entrance_distance_m",
        entrance_validation["minimum_entrance_point_distance_m"],
    )
    if magnitude is None:
        trajectory_signed = None
    else:
        trajectory_signed = signed_distance(match["position_xy"], magnitude, tangent)
    fit_signed = None
    if fit_distance is not None:
        fit_line = np.asarray(fit_distance["fit_line_xy"], dtype=float)
        if fit_line.shape != (2, 2) or not np.isfinite(fit_line).all():
            raise ValueError("Fitted trajectory line must contain finite XY coordinates.")
        direction = fit_line[1] - fit_line[0]
        alignment = direction @ overall
        if abs(alignment) > 1e-12:
            direction = direction if alignment > 0 else -direction
            fit_signed = signed_distance(fit_distance["closest_point_xy"], fit_distance["distance_m"], direction)
    return trajectory_signed, fit_signed


def separation_schedule(start, end, separation_step, plot_step):
    """Merge inclusive, nanosecond-precise separation and frame-plot schedules."""
    def nanoseconds(value):
        try:
            seconds = Decimal(str(value))
            ns = seconds * 1_000_000_000
            if not seconds.is_finite() or ns != ns.to_integral_value():
                raise ValueError(f"Timestamp or step must be finite and precise to a nanosecond: {value}")
            return int(ns)
        except InvalidOperation as error:
            raise ValueError(f"Invalid timestamp or step: {value}") from error

    start_ns, end_ns = nanoseconds(start), nanoseconds(end)
    separation_ns, plot_ns = nanoseconds(separation_step), nanoseconds(plot_step)
    if start_ns > end_ns or separation_ns <= 0 or plot_ns <= 0:
        raise ValueError("End must not precede start and timestamp steps must be positive.")
    separation_times = set(range(start_ns, end_ns + 1, separation_ns))
    plot_times = set(range(start_ns, end_ns + 1, plot_ns))
    for timestamp in sorted(separation_times | plot_times):
        text = format(Decimal(timestamp) / 1_000_000_000, "f")
        if "." not in text:
            text += ".0"
        yield text, timestamp in separation_times, timestamp in plot_times


def save_separation_trend(output_folder, samples, pose_label="GNSS"):
    """Save pose-to-transformed-EOR distances, retaining gaps for missing values."""
    output_folder = Path(output_folder)
    with (output_folder / "minimum_separation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp_seconds", "minimum_separation_m", "nearest_gnss_timestamp_seconds"))
        writer.writerows(samples)
    figure, axes = plt.subplots()
    try:
        axes.plot(
            [float(timestamp) for timestamp, _, _ in samples],
            [float("nan") if distance is None else distance for _, distance, _ in samples],
            marker=".", linewidth=1,
        )
        axes.set_xlabel("Time from selected MCAP start (s)")
        axes.set_ylabel(f"Minimum {pose_label}-to-transformed-EOR separation (m)")
        axes.set_title("Minimum separation over time")
        axes.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(output_folder / "minimum_separation.png")
    finally:
        plt.close(figure)


def save_entrance_position_table(output_path, frames):
    """Write entrance positions and distances relative to the first available entrance."""
    reference = None
    uses_gnss_entrance = any(
        frame["validation"]["entrance_line_alignment"] is not None
        and "entrance_to_gnss_entrance_distance_m" in frame["validation"]["entrance_line_alignment"]
        for frame in frames
    )
    with Path(output_path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "timestamp_seconds", "entrance_x_m", "entrance_y_m",
            "distance_from_first_entrance_m", "anchor_segment_index",
            "entrance_to_infinite_fit_cm", "entrance_to_gnss_entrance_cm" if uses_gnss_entrance
            else "minimum_entrance_to_trajectory_cm",
        ))
        for frame in frames:
            validation = frame["validation"]
            alignment = validation["entrance_line_alignment"]
            fit = validation["entrance_to_trajectory_fit"]
            anchor = frame["final_sor_line"]
            if alignment is None:
                x = y = distance = trajectory_distance = None
            else:
                x, y = alignment["entrance_line_xy"][0]
                position = np.asarray([x, y], dtype=float)
                if reference is None:
                    reference = position
                distance = float(np.linalg.norm(position - reference))
                entrance_distance = alignment.get(
                    "entrance_to_gnss_entrance_distance_m",
                    alignment["minimum_entrance_point_distance_m"],
                )
                trajectory_distance = None if entrance_distance is None else 100 * entrance_distance
            writer.writerow((
                frame["timestamp_seconds"], x, y, distance,
                None if anchor is None else anchor["anchor_segment_index"],
                None if fit is None else 100 * fit["distance_m"],
                trajectory_distance,
            ))


def plot_segment_start_neighborhoods(axes, result, radius, entrance_validation,
                                     neighbor_radius, first_plot_number):
    """Plot original cloud points within an XY radius of each retained start."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Segment start neighborhood radius must be finite and positive.")
    starts = result["segment_starts"]
    if not starts:
        axes.flat[0].text(0.5, 0.5, "No retained segment starts",
                          ha="center", va="center", transform=axes.flat[0].transAxes)
        for ax in axes.flat:
            ax.set_axis_off()
        return {}
    points = result["xyz_world"][:, :2]
    ids = result["segment_ids"]
    anchor = result["final_start_line_fit"]
    anchor_index = None if anchor is None else anchor["anchor_segment_index"]
    for plot_number, (ax, (index, start, neighbors, density)) in enumerate(
        zip(axes.flat, starts), start=first_plot_number
    ):
        inside = np.sum((points - start[:2]) ** 2, axis=1) <= radius ** 2
        segment_mask = ids == index
        inlier_mask = np.zeros(len(points), dtype=bool)
        inlier_mask[segment_mask] = result["individual_fits"][index]["inlier_mask"]
        for mask, color, label in (
            (inside & inlier_mask, "deepskyblue", "Segment first-fit inliers"),
            (inside & segment_mask & ~inlier_mask, "red", "Segment first-fit outliers"),
            (inside & ~segment_mask, "gray", "Other/unassigned cloud points"),
        ):
            ax.scatter(points[mask, 0], points[mask, 1], s=6, c=color,
                       alpha=0.7, label=label, rasterized=True)
        line = result["common_fits"][index]["line_xy"]
        ax.plot(line[:, 0], line[:, 1], color="yellow", linewidth=1.5,
                label="Common-heading fit")
        ax.scatter(start[0], start[1], marker="P", s=100, c="lime",
                   edgecolors="black", zorder=5, label="Projected segment start")
        ax.add_patch(plt.Circle(start[:2], radius, color="white", fill=False,
                                linestyle="--", linewidth=1))
        lower = start[:2] - radius * 1.1
        upper = start[:2] + radius * 1.1
        ax.set_aspect("equal")
        ax.set_xlabel("World X (m)")
        ax.set_ylabel("World Y (m)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        status = "supported" if density else "fallback"
        if index == anchor_index:
            status += ", anchor"
            if entrance_validation is None:
                status += "\nGNSS-based reference unavailable"
            else:
                entrance = entrance_validation["entrance_line_xy"][0]
                match = entrance_validation["trajectory_start_match"]["position_xy"]
                reference = start[:2] + np.asarray(match) - np.asarray(entrance)
                ax.plot([start[0], reference[0]], [start[1], reference[1]],
                        color="magenta", linestyle="--", linewidth=1)
                ax.scatter(reference[0], reference[1], marker="X", s=110,
                           c="magenta", edgecolors="black", zorder=6,
                           label="GNSS-based anchor reference")
                status += f"\nReference offset: {np.linalg.norm(reference - start[:2]) * 100:.2f} cm"
                lower = np.minimum(lower, reference - radius * 0.1)
                upper = np.maximum(upper, reference + radius * 0.1)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_title(f"Plot {plot_number}: Segment {index} | {status}\n"
                     f"Candidate neighbors within {neighbor_radius:g} m: {neighbors}\n"
                     f"{np.count_nonzero(inside)} cloud points in circle")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(starts):]:
        ax.set_axis_off()
    legend = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    return legend


def save_segment_start_neighborhoods(output_path, result, timestamp_seconds,
                                     radius, entrance_validation, neighbor_radius):
    """Save a frame's neighborhood plots together in a separate image."""
    columns = min(3, max(1, len(result["segment_starts"])))
    rows = max(1, (len(result["segment_starts"]) + columns - 1) // columns)
    height = 5.5 * rows + 2.6
    with plt.ioff():
        figure, axes = plt.subplots(rows, columns, figsize=(7 * columns, height), squeeze=False)
    try:
        figure.subplots_adjust(top=1 - 1.6 / height, bottom=1.1 / height,
                               hspace=0.65, wspace=0.25)
        legend = plot_segment_start_neighborhoods(
            axes, result, radius, entrance_validation, neighbor_radius, 6
        )
        figure.suptitle(
            f"Segment start neighborhoods | frame {timestamp_seconds} s | XY radius {radius:g} m"
        )
        if legend:
            figure.legend(legend.values(), legend.keys(), loc="lower center",
                          bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=9)
        figure.savefig(output_path)
    finally:
        plt.close(figure)


def plot_trajectory_corridor(axes, xyz_world, fit_line_xy, spacing_m):
    """Plot points within one EOR spacing of the finite fit in world XY."""
    points = np.asarray(xyz_world)
    line = np.asarray(fit_line_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("Point cloud must have at least two coordinates per point.")
    if line.shape != (2, 2) or not np.isfinite(line).all():
        raise ValueError("Trajectory fit must have two finite XY endpoints.")
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("EOR spacing must be finite and positive.")
    direction = line[1] - line[0]
    length = np.linalg.norm(direction)
    if length <= 1e-8:
        raise ValueError("Trajectory fit must have distinct endpoints.")
    direction /= length
    relative = points[:, :2] - line[0]
    along = relative @ direction
    across = relative @ np.array([-direction[1], direction[0]])
    inside = (along >= 0) & (along <= length) & (np.abs(across) <= spacing_m)
    axes.scatter(
        points[inside, 0], points[inside, 1], s=4, color="lightgray",
        alpha=0.7, linewidths=0, zorder=1, rasterized=True,
        label=f"Point cloud within {spacing_m:.2f} m of fit (XY)",
    )


def plot_gnss_trajectory(axes, gnss_path):
    """Plot the validation trajectory and include it in the current view."""
    trajectory, = axes.plot(
        gnss_path[:, 0], gnss_path[:, 1], color="red", linestyle="-",
        marker=".", markersize=2, linewidth=1.5, zorder=6,
        label="GNSS trajectory (validation window)",
    )
    xlim, ylim = axes.get_xlim(), axes.get_ylim()
    axes.set_xlim(min(xlim[0], gnss_path[:, 0].min() - 0.5),
                  max(xlim[1], gnss_path[:, 0].max() + 0.5))
    axes.set_ylim(min(ylim[0], gnss_path[:, 1].min() - 0.5),
                  max(ylim[1], gnss_path[:, 1].max() + 0.5))
    return trajectory


def add_interactive_legend(figure, axes, layers):
    """Make each legend entry toggle all artists belonging to its layer."""
    legend = axes.legend(
        [artists[0] for artists in layers.values()], list(layers),
        loc="upper left", bbox_to_anchor=(0.68, 0.93),
        bbox_transform=figure.transFigure, fontsize=8,
    )
    targets = {}
    for handle, text, artists in zip(legend.legend_handles, legend.get_texts(), layers.values()):
        handle.set_picker(True)
        text.set_picker(True)
        targets[handle] = (handle, text, artists)
        targets[text] = (handle, text, artists)

    def toggle(event):
        if event.artist not in targets:
            return
        handle, text, artists = targets[event.artist]
        visible = not artists[0].get_visible()
        for artist in artists:
            artist.set_visible(visible)
        handle.set_alpha(1.0 if visible else 0.25)
        text.set_alpha(1.0 if visible else 0.35)
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("pick_event", toggle)
    return legend


def save_interactive_html(figure, legend, layers, output_path):
    """Save an offline HTML copy whose checkboxes toggle the plotted SVG layers."""
    layer_ids = []
    saved_artists = []
    for index, (artists, handle, text) in enumerate(
        zip(layers.values(), legend.legend_handles, legend.get_texts())
    ):
        ids = []
        for artist_index, artist in enumerate(artists):
            gid = f"layer-{index}-artist-{artist_index}"
            saved_artists.append((artist, artist.get_gid(), artist.get_rasterized()))
            artist.set_gid(gid)
            artist.set_rasterized(False)
            ids.append(gid)
            arrow = getattr(artist, "arrow_patch", None)
            if arrow is not None:
                arrow_gid = f"{gid}-arrow"
                saved_artists.append((arrow, arrow.get_gid(), arrow.get_rasterized()))
                arrow.set_gid(arrow_gid)
                ids.append(arrow_gid)
        legend_ids = [f"layer-{index}-legend-handle", f"layer-{index}-legend-text"]
        for artist, gid in zip((handle, text), legend_ids):
            saved_artists.append((artist, artist.get_gid(), artist.get_rasterized()))
            artist.set_gid(gid)
        layer_ids.append({"artists": ids, "legend": legend_ids})

    svg = StringIO()
    try:
        with matplotlib.rc_context({"svg.image_inline": True, "svg.fonttype": "none"}):
            figure.savefig(svg, format="svg")
    finally:
        for artist, gid, rasterized in saved_artists:
            artist.set_gid(gid)
            artist.set_rasterized(rasterized)
    svg_text = svg.getvalue()
    svg_start = svg_text.find("<svg")
    if svg_start < 0:
        raise ValueError("Matplotlib did not produce an SVG plot.")
    controls = "\n".join(
        f'<label><input type="checkbox" id="toggle-{index}" checked> {html.escape(label)}</label>'
        for index, label in enumerate(layers)
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interactive row detection</title>
<style>
body {{ margin: 0; background: #111; color: #eee; font: 14px sans-serif; }}
main {{ display: flex; align-items: flex-start; gap: 1rem; padding: 1rem; }}
aside {{ min-width: 17rem; max-width: 22rem; }}
label {{ display: block; margin: 0.4rem 0; }}
.plot {{ flex: 1; min-width: 0; }}
.plot svg {{ width: 100%; height: auto; cursor: grab; touch-action: none; user-select: none; }}
.plot svg.panning {{ cursor: grabbing; }}
@media (max-width: 800px) {{ main {{ flex-direction: column; }} .plot {{ width: 100%; }} }}
</style></head><body><main>
<aside><h2>Plot layers</h2><p>Toggle layers here or click the plot legend.</p>
<p>Scroll over the plot to zoom; drag to pan.</p>
<button type="button" id="reset-view">Reset view</button>
{controls}
</aside><div class="plot">{svg_text[svg_start:]}</div>
</main><script>
const svg = document.querySelector(".plot svg");
const originalView = svg.getAttribute("viewBox");
const originalWidth = svg.viewBox.baseVal.width;
let drag = null;
svg.addEventListener("wheel", event => {{
  if (event.deltaY === 0) return;
  event.preventDefault();
  const view = svg.viewBox.baseVal;
  const scale = event.deltaY < 0 ? 0.9 : 1 / 0.9;
  const newWidth = Math.max(originalWidth / 20, Math.min(originalWidth * 4, view.width * scale));
  const factor = newWidth / view.width;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  svg.setAttribute("viewBox", [
    point.x - (point.x - view.x) * factor,
    point.y - (point.y - view.y) * factor,
    newWidth, view.height * factor
  ].join(" "));
}}, {{ passive: false }});
svg.addEventListener("pointerdown", event => {{
  if (event.button !== 0 || event.target.closest('[id$="-legend-handle"], [id$="-legend-text"]')) return;
  event.preventDefault();
  const view = svg.viewBox.baseVal;
  const inverse = svg.getScreenCTM().inverse();
  drag = {{
    pointerId: event.pointerId, inverse,
    point: new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse),
    x: view.x, y: view.y, width: view.width, height: view.height
  }};
  svg.setPointerCapture(event.pointerId);
  svg.classList.add("panning");
}});
svg.addEventListener("pointermove", event => {{
  if (!drag || event.pointerId !== drag.pointerId) return;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(drag.inverse);
  svg.setAttribute("viewBox", [
    drag.x - (point.x - drag.point.x), drag.y - (point.y - drag.point.y),
    drag.width, drag.height
  ].join(" "));
}});
function endDrag(event) {{
  if (!drag || event.pointerId !== drag.pointerId) return;
  drag = null;
  svg.classList.remove("panning");
}}
svg.addEventListener("pointerup", endDrag);
svg.addEventListener("pointercancel", endDrag);
svg.addEventListener("lostpointercapture", endDrag);
document.getElementById("reset-view").addEventListener("click", () => {{
  svg.setAttribute("viewBox", originalView);
}});

const layers = {json.dumps(layer_ids)};
layers.forEach((layer, index) => {{
  const checkbox = document.getElementById(`toggle-${{index}}`);
  function update() {{
    layer.artists.forEach(id => {{
      const item = document.getElementById(id);
      if (item) item.style.display = checkbox.checked ? "" : "none";
    }});
    layer.legend.forEach(id => {{
      const item = document.getElementById(id);
      if (item) item.style.opacity = checkbox.checked ? "1" : "0.3";
    }});
  }}
  checkbox.addEventListener("change", update);
  layer.legend.forEach(id => {{
    const item = document.getElementById(id);
    if (item) {{
      item.style.cursor = "pointer";
      item.addEventListener("click", () => {{ checkbox.checked = !checkbox.checked; update(); }});
    }}
  }});
}});
</script></body></html>"""
    Path(output_path).write_text(document, encoding="utf-8")


def make_frame_summary(result, timestamp_seconds, cloud_count, max_gnss_offset_s, validation):
    """Collect compact per-frame geometry and diagnostics without the point cloud."""
    def fit_summary(fit):
        if fit is None:
            return None
        return {
            "line_xy": fit["line_xy"],
            "direction_xy": fit["direction"],
            "inlier_rmse_m": fit["inlier_rmse"],
            "inlier_count": int(np.count_nonzero(fit["inlier_mask"])),
            "fit_point_count": fit["fit_point_count"],
        }

    start_line = result["start_line_fit"]
    eor_line = result.get("end_of_row_line_fit")
    sor_line_summary = None
    if start_line is not None:
        sor_line_summary = {
            "line_xy": start_line["line_xy"],
            "segment_indices": start_line["segment_indices"],
        }
        if "cutoff_distances" in start_line:
            sor_line_summary["cutoff_distances_m"] = {
                str(key): value for key, value in start_line["cutoff_distances"].items()
            }
        if "excluded_segment_indices" in start_line:
            sor_line_summary["excluded_segment_indices"] = start_line["excluded_segment_indices"]
    return {
        "timestamp_seconds": float(timestamp_seconds),
        "cloud_count": cloud_count,
        "point_count": len(result["xyz_world"]),
        "max_cloud_to_gnss_offset_seconds": max_gnss_offset_s,
        "computation_time_ms": result["computation_time_ms"],
        "gnss_position_xyz": [
            result["gnss_position"].x, result["gnss_position"].y, result["gnss_position"].z
        ],
        "gnss_heading_deg": float(np.degrees(result["gnss_heading"])),
        "segments": [
            {
                "segment_index": index,
                "point_count": len(segment),
                "individual_fit": fit_summary(individual),
                "common_heading_fit": fit_summary(common),
            }
            for index, (segment, individual, common) in enumerate(zip(
                result["segments"], result["individual_fits"], result["common_fits"]
            ))
        ],
        "fov_excluded_segment_indices": result["fov_excluded_segment_indices"],
        "segment_starts": [
            {"segment_index": index, "position_xyz": point,
             "neighbor_count": neighbors, "density_passed": density}
            for index, point, neighbors, density in result["segment_starts"]
        ],
        **({"path_entrances_xyz": result["path_start_points"]}
           if "path_start_points" in result else {}),
        "recorded_end_of_row_xyz": result["recorded_end_of_row_xyz"],
        "extended_end_of_row_xyz": result["end_of_row_xyz"],
        "midpoints_xyz": result["midpoints"],
        **({"transformed_end_of_row_xyz": result["transformed_end_of_row_xyz"]}
           if "transformed_end_of_row_xyz" in result else {}),
        **({"transformed_midpoints_xyz": result["transformed_midpoints"]}
           if "transformed_midpoints" in result else {}),
        "recorded_eor_line": (
            {"line_xy": eor_line["line_xy"], "angle_from_local_x_deg": float(np.degrees(eor_line["angle_rad"]))}
            if eor_line is not None else None
        ),
        "initial_sor_line": sor_line_summary,
        "final_sor_line": result.get("final_start_line_fit"),
        "initial_start_to_midpoint_transform": result["start_midpoint_transform"],
        "validation": validation,
    }


def write_run_summary(path, summary):
    """Write strict JSON, converting NumPy arrays and scalars without rounding."""
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__} to JSON.")

    Path(path).write_text(
        json.dumps(summary, default=convert, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
