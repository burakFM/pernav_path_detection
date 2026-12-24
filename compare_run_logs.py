"""Compare Edward result-folder metrics from run.log files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TIMESTAMP_RE = re.compile(r"^Processing timestamp:\s*([-+]?\d+(?:\.\d+)?)")
TRANSFORM_RE = re.compile(
    r"^Heading:\s*([-+]?\d+(?:\.\d+)?)\s*deg;\s*"
    r"X:\s*([-+]?\d+(?:\.\d+)?)\s*m;\s*"
    r"Y:\s*([-+]?\d+(?:\.\d+)?)\s*m;\s*"
    r"RMSE:\s*([-+]?\d+(?:\.\d+)?)\s*m"
)
EOR_DISTANCE_RE = re.compile(
    r"^Minimum GNSS-path-to-transformed-end-of-row distance:\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*m at t=([-+]?\d+(?:\.\d+)?)\s*s"
)
PATH_DISTANCE_RE = re.compile(
    r"^Minimum GNSS-path-to-path-entrance distance:\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*m at t=([-+]?\d+(?:\.\d+)?)\s*s"
)
COMPUTATION_TIME_RE = re.compile(
    r"^process_world_cloud computation time:\s*"
    r"([-+]?\d+(?:\.\d+)?)\s*ms"
)
PLOT_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


@dataclass
class Metrics:
    timestamp: float
    computation_time_ms: float = np.nan
    heading_deg: float = np.nan
    transform_x_m: float = np.nan
    transform_y_m: float = np.nan
    transform_rmse_m: float = np.nan
    eor_distance_m: float = np.nan
    eor_nearest_time_s: float = np.nan
    path_distance_m: float = np.nan
    path_nearest_time_s: float = np.nan


def parse_log(log_path: Path) -> list[Metrics]:
    """Parse timestamped comparison metrics from one run.log file."""
    records: dict[float, Metrics] = {}
    current: Metrics | None = None

    for line in log_path.read_text(encoding="utf-8").splitlines():
        timestamp_match = TIMESTAMP_RE.match(line)
        if timestamp_match:
            timestamp = float(timestamp_match.group(1))
            current = Metrics(timestamp=timestamp)
            records[timestamp] = current
            continue
        if current is None:
            continue

        computation_time_match = COMPUTATION_TIME_RE.match(line)
        if computation_time_match:
            current.computation_time_ms = float(computation_time_match.group(1))
            continue

        transform_match = TRANSFORM_RE.match(line)
        if transform_match:
            (
                current.heading_deg,
                current.transform_x_m,
                current.transform_y_m,
                current.transform_rmse_m,
            ) = map(float, transform_match.groups())
            continue

        eor_match = EOR_DISTANCE_RE.match(line)
        if eor_match:
            current.eor_distance_m, current.eor_nearest_time_s = map(
                float, eor_match.groups()
            )
            continue

        path_match = PATH_DISTANCE_RE.match(line)
        if path_match:
            current.path_distance_m, current.path_nearest_time_s = map(
                float, path_match.groups()
            )

    return [records[timestamp] for timestamp in sorted(records)]


def result_label(folder: Path) -> str:
    """Return a readable unique label for a result folder."""
    parts = folder.parts
    if "results" in parts:
        results_index = parts.index("results")
        relative_parts = parts[results_index + 1 :]
        if relative_parts:
            return "/".join(relative_parts)
    return folder.name


def write_csv(output_path: Path, datasets: list[tuple[str, list[Metrics]]]) -> None:
    fieldnames = [
        "method",
        "timestamp_s",
        "computation_time_ms",
        "heading_deg",
        "transform_x_m",
        "transform_y_m",
        "transform_rmse_m",
        "eor_distance_m",
        "eor_nearest_time_s",
        "path_distance_m",
        "path_nearest_time_s",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for label, records in datasets:
            for record in records:
                writer.writerow({
                    "method": label,
                    "timestamp_s": record.timestamp,
                    "computation_time_ms": record.computation_time_ms,
                    "heading_deg": record.heading_deg,
                    "transform_x_m": record.transform_x_m,
                    "transform_y_m": record.transform_y_m,
                    "transform_rmse_m": record.transform_rmse_m,
                    "eor_distance_m": record.eor_distance_m,
                    "eor_nearest_time_s": record.eor_nearest_time_s,
                    "path_distance_m": record.path_distance_m,
                    "path_nearest_time_s": record.path_nearest_time_s,
                })


def plot_datasets(
    output_path: Path, datasets: list[tuple[str, list[Metrics]]]
) -> None:
    metric_definitions = (
        ("computation_time_ms", "process_world_cloud computation time [ms]"),
        ("heading_deg", "Heading correction [deg]"),
        ("transform_x_m", "Transform X [cm]"),
        ("transform_y_m", "Transform Y [cm]"),
        ("transform_rmse_m", "Start-to-midpoint RMSE [cm]"),
        ("eor_distance_m", "GNSS-to-transformed-EOR distance [cm]"),
        ("path_distance_m", "GNSS-to-path-entrance distance [cm]"),
    )
    centimeter_metrics = {
        "transform_x_m",
        "transform_y_m",
        "transform_rmse_m",
        "eor_distance_m",
        "path_distance_m",
    }
    figure, axes = plt.subplots(4, 2, figsize=(14, 16), sharex=True)
    axes = axes.ravel()

    for axis, (field_name, title) in zip(axes, metric_definitions):
        for dataset_index, (label, records) in enumerate(datasets):
            timestamps = np.asarray([record.timestamp for record in records])
            values = np.asarray([getattr(record, field_name) for record in records])
            if field_name in centimeter_metrics:
                values = values * 100.0
            valid = np.isfinite(values)
            axis.plot(
                timestamps[valid],
                values[valid],
                marker="o",
                linewidth=1.5,
                markersize=4,
                label=label,
                color=PLOT_COLORS[dataset_index % len(PLOT_COLORS)],
            )
        axis.set_title(title)
        axis.set_ylabel(title)
        axis.grid(True, alpha=0.3)
        axis.legend()

    axes[-2].set_xlabel("Processing timestamp [s]")
    axes[-1].set_xlabel("Processing timestamp [s]")
    figure.suptitle("Edward row-fitting comparison")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_interactive_html(
    output_path: Path, datasets: list[tuple[str, list[Metrics]]]
) -> None:
    metric_definitions = (
        (
            "computation_time_ms",
            "process_world_cloud computation time",
            "ms",
            1.0,
        ),
        ("heading_deg", "Heading correction", "deg", 1.0),
        ("transform_x_m", "Transform X", "cm", 100.0),
        ("transform_y_m", "Transform Y", "cm", 100.0),
        ("transform_rmse_m", "Start-to-midpoint RMSE", "cm", 100.0),
        (
            "eor_distance_m",
            "GNSS-to-transformed-EOR distance",
            "cm",
            100.0,
        ),
        (
            "path_distance_m",
            "GNSS-to-path-entrance distance",
            "cm",
            100.0,
        ),
    )
    traces = []
    for metric_index, (field_name, title, unit, scale) in enumerate(
        metric_definitions
    ):
        axis_number = metric_index + 1
        axis_suffix = "" if axis_number == 1 else str(axis_number)
        for dataset_index, (label, records) in enumerate(datasets):
            points = [
                (record.timestamp, getattr(record, field_name) * scale)
                for record in records
                if np.isfinite(getattr(record, field_name))
            ]
            traces.append({
                "x": [point[0] for point in points],
                "y": [point[1] for point in points],
                "mode": "lines+markers",
                "name": label,
                "legendgroup": label,
                "showlegend": metric_index == 0,
                "line": {
                    "color": PLOT_COLORS[dataset_index % len(PLOT_COLORS)]
                },
                "marker": {
                    "color": PLOT_COLORS[dataset_index % len(PLOT_COLORS)]
                },
                "xaxis": f"x{axis_suffix}",
                "yaxis": f"y{axis_suffix}",
                "hovertemplate": (
                    f"{label}<br>Timestamp: %{{x:.3f}} s"
                    f"<br>{title}: %{{y:.3f}} {unit}<extra></extra>"
                ),
            })

    layout = {
        "title": "Edward row-fitting comparison",
        "hovermode": "closest",
        "grid": {"rows": 4, "columns": 2, "pattern": "independent"},
        "height": 1200,
        "width": 1400,
        "legend": {"orientation": "h"},
    }
    for metric_index, (_, title, unit, _) in enumerate(metric_definitions):
        axis_number = metric_index + 1
        axis_suffix = "" if axis_number == 1 else str(axis_number)
        layout[f"xaxis{axis_suffix}"] = {"title": "Processing timestamp [s]"}
        layout[f"yaxis{axis_suffix}"] = {"title": f"{title} [{unit}]"}

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Edward row-fitting comparison</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
</head>
<body>
  <div id="comparison-plot"></div>
  <script>
    const data = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    Plotly.newPlot("comparison-plot", data, layout, {{responsive: true}});
  </script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare metrics from Edward result-folder run.log files."
    )
    parser.add_argument(
        "result_folders",
        nargs="+",
        type=Path,
        help="Result folders containing run.log files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output folder for comparison.csv and comparison.png "
            "(default: the second result folder)."
        ),
    )
    args = parser.parse_args()

    datasets: list[tuple[str, list[Metrics]]] = []
    labels: set[str] = set()
    for folder in args.result_folders:
        folder = folder.resolve()
        log_path = folder / "run.log"
        if not folder.is_dir():
            parser.error(f"Result folder does not exist: {folder}")
        if not log_path.is_file():
            parser.error(f"run.log does not exist: {log_path}")
        label = result_label(folder)
        if label in labels:
            parser.error(f"Result-folder labels are not unique: {label}")
        labels.add(label)
        records = parse_log(log_path)
        if not records:
            parser.error(f"No processing timestamps found in: {log_path}")
        datasets.append((label, records))

    output_folder = (
        args.output if args.output is not None else args.result_folders[1]
    ).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    csv_path = output_folder / "comparison.csv"
    plot_path = output_folder / "comparison.png"
    interactive_plot_path = output_folder / "comparison.html"
    write_csv(csv_path, datasets)
    plot_datasets(plot_path, datasets)
    write_interactive_html(interactive_plot_path, datasets)
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {interactive_plot_path}")


if __name__ == "__main__":
    main()
