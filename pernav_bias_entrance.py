# %% Imports and setup
"""Computes a Start  Row algorithm on a ROS 2 MCAP bag without installing ROS.
By: Edward Kikken
Date: 2024-010-26

In VS Code, run these cells in order using Run Cell (Shift+Enter).
Edit the bag settings and read/filter cells to select a timestamp and plot options.
In an interactive notebook, click a legend symbol or label to toggle its layer.
Each frame saves a main PNG in png/ and a separate neighborhood image in
segment_start_neighborhoods/. The output folder ends in _vine_width_bias.
It also saves data in entrance_inspection/ for a viewer with an interactive
Plot 1 and static Plots 2–5. Start the viewer with:
    python Edward/pernav_entrance_viewer.py
Choose File > Open Folder and select an entrance_inspection folder to browse
its frames on the left. File > Open and a command-line .npz path also work.
The viewer requires Tk; scroll to zoom, drag with the toolbar pan tool,
use Layers to open the scrollable layer controls, and Distances to see the
adjacent-segment distances and per-segment boundary widths saved with each
newly generated frame. Full-frame files open with a default subset of layers
visible; the remaining layers can be enabled in Layers.
Use Measure XY and click two points in Plot 1 to measure
their XY distance; Clear removes the measurement. Disable pan/zoom first.
Plots 1–5 identify the main cloud, camera, trajectory, distance trend and anchor
trend; neighborhood plots are numbered from 6 in displayed order per frame.
The neighborhood plots show all original cloud points within 1 m in world XY
of each retained projected start.
The plots distinguish first-fit inliers, outliers, and other cloud points.
Each title also shows the original candidate's neighbor count and search radius;
the highest count among supported starts selects the anchor.
On the anchor plot, the GNSS-based reference shifts the detected anchor by
the vector from the selected entrance to its closest validation trajectory point,
preserving the current entrance-to-anchor offset. It is not ground truth.
Plot 1 shows the front midpoint of the configured chassis rectangle. The
entrance distance is measured from the frame's rear-axle pose to the GNSS
entrance point along the validation trajectory (arc length, not straight line).
The GNSS entrance is where the validation trajectory crosses the infinite
EOR-angle SOR line, choosing the crossing nearest the selected anchor entrance;
it can be interpolated from future validation poses.
Each PNG shows entrance validation distances against rear-axle-to-GNSS-entrance
trajectory distance (decreasing left to right), and the selected-anchor trend over time.
Plot 4 signs those distances positive when the entrance lies left of the
into-row trajectory; the standalone trend and saved distances remain absolute.
Both include frames from the first through the current frame, with gaps where
data is unavailable.
The PNG includes the closest /image_rgb camera image within 0.5 s of the
frame's bag recording time; set image_topic to "" to disable the camera panel.
The output folder also contains run.log and summary.json with per-frame results.
entrance_position_table.csv lists each frame's entrance XY, its distance from
the first available entrance, anchor segment, and validation distances. Missing
values are left blank; position distances are in metres and validation distances
are in centimetres.
It also saves entrance_distance_over_time.png comparing entrance-to-trajectory
and entrance-to-infinite-fit distances, with unavailable frames left as gaps.
Frame plots include the configured validation trajectory and a separately
configured visualization-only trajectory, both using the same time window.
Each PNG also shows the selected entrance, into-row trajectory, its
least-squares fit and accumulated cloud points within one recorded EOR spacing
on each side of the displayed finite fit
in a separate XY plot; its horizontal and vertical scales may differ.
Set gnss_topic_only_line to "" to omit the visualization-only trajectory.
The validation pose is also used to place the cloud, so validation is not
independent. Existing summary fields containing "gnss" hold validation poses.
When enabled, chassis exclusion is outlined at the frame's rear-axle pose,
using the rear-axle XY rectangle at Z=0. After accumulation, points within
that rectangle's world XY footprint are removed at all heights; individual
clouds are not filtered at their own capture times.

Install dependencies:
    python -m pip install rosbags numpy matplotlib scipy scikit-image ipympl

Set mcap_file_path and metadata_path separately. Only the selected MCAP is read;
metadata validates that its filename belongs to the recording. Relative timestamps
are seconds from the start of the selected MCAP. Point clouds
within a window ending at the requested timestamp are concatenated, then placed
in the world frame using the last configured validation pose strictly before
each cloud timestamp.
For each frame, use the latest end-of-row message at or before the frame time
that contains at least one finite position. There is no maximum message age.
The cloud is split by lines following each end-of-row pose's local X-axis.
End-of-row poses are extrapolated at each edge using the nearest pair's spacing
until the cloud is covered or the configured cross-row extension limit is reached.
Segmentation excludes points more than the configured distance after the
end-of-row line, measured in the positive local X direction.
Projected starts farther than the configured XY distance from every end-of-row
point (including extrapolated points) are excluded before start-line fitting.
The sides of the segment starts relative to the validation trajectory are found
where the trajectory enters the rows across the fitted recorded EOR line, using
the travel direction there (left positive). Only starts within one recorded EOR
spacing of the trajectory (adjacent rows) are eligible, so no closer row can
appear later. The closest eligible start on each side is a candidate. The first
candidate to appear becomes the anchor segment (the closest one if both appear
together) and stays the anchor, tracked by its row position across frames,
until it can no longer be detected. The SOR line passes through
the anchor start at the angle that a line fitted to the recorded end-of-row
points makes with their local X-axis.
Start candidates and their neighbour counts use the first RANSAC fit's inliers
from the original segment, before projection onto the common-heading fit.
The projected start used as the SOR anchor is marked on frame plots.
Path entrances are placed along the SOR line at half-spacing offsets from the
anchor, using the median adjacent recorded EOR spacing in XY. A second path
entrance set uses the same offsets from the point where the SOR line crosses the
fit line of the closest segment on the other side of the trajectory. Both sets
are validated separately and shown together in Plots 1, 3, 4 and 5.
Plot 1 also marks each crossing of the SOR line with an available finite
common-heading fit and shows an EOR-spaced entrance set around that crossing.
These additional sets are saved in the frame summary for later analysis.
Plot 4 shows the shortest XY distance from the GNSS entrance to the orange
entrances for each additional segment. The anchor and second segments are
already represented by their blue and green series, so they are excluded.
It also shows the average observed boundary width across segments with valid
green start markers, using the same widths listed in the viewer Distances window.
Each entrance has a 4 m plot line parallel to the common row heading, directed
into the rows (opposite the EOR local X-axis used by the headland cutoff).
Select the entrance point closest to the validation trajectory polyline.
Report its XY distance to the trajectory/SOR crossing (yellow X).
Highlight up to 10 m along the trajectory from that closest point, in the
direction that initially points into the rows, and fit an orthogonal
least-squares line to its selected positions. Report the minimum distance
from the selected entrance point to the infinitely extended fitted line.
The entrance's nearest trajectory point is used for alignment validation; the
GNSS entrance point is the trajectory/SOR crossing. Both may be interpolated
between recorded positions and may include future poses. The visualization-only
trajectory is not used in either calculation. The second set's path entrances are
validated against the anchor's into-row trajectory, fit and GNSS entrance point.
The output image lists perpendicular XY distances between adjacent segment
common-heading fit lines, excluding pairs where either fit is unavailable.
Plot 1 also shows two lines per fitted segment with a density-supported green
start marker, parallel to the common heading, enclosing all original first-fit
inliers in XY. Their separation is the full
observed inlier spread, not necessarily the true width of the vines.
For each such segment, mark the midpoint of the boundary endpoints nearest its
retained start.
Report straight-line XY distances between adjacent available midpoints.
Project the midpoints orthogonally onto the infinitely extended final SOR line
and report distances between adjacent projected points as well.
Line fitting caps dense XY cells using fitting_voxel_size and
fitting_max_points_per_voxel. Density searches use the first-fit inlier mask
on the original segment, not just the fitting sample. Plotting retains original
points. Set downsample_fitting=False for unsampled fitting.
"""

import argparse
import atexit
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("module://ipympl.backend_nbagg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.style.use('dark_background')
import numpy as np
from PIL import Image
try:
    from pernav_plot_outputs import (
        add_interactive_legend,
        make_frame_summary,
        plot_trajectory_corridor,
        plot_gnss_trajectory,
        save_entrance_position_table,
        save_segment_start_neighborhoods,
        separation_schedule,
        signed_entrance_plot_distances,
        write_run_summary,
    )
except ModuleNotFoundError as error:
    if error.name != "pernav_plot_outputs":
        raise
    from Edward.pernav_plot_outputs import (
        add_interactive_legend,
        make_frame_summary,
        plot_trajectory_corridor,
        plot_gnss_trajectory,
        save_entrance_position_table,
        save_segment_start_neighborhoods,
        separation_schedule,
        signed_entrance_plot_distances,
        write_run_summary,
    )
try:
    from pernav_entrance_viewer import save_frame_inspection
except ModuleNotFoundError as error:
    if error.name != "pernav_entrance_viewer":
        raise
    from Edward.pernav_entrance_viewer import save_frame_inspection
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
try:
    from pernav_bag_input import validate_bag_input
except ModuleNotFoundError as error:
    if error.name != "pernav_bag_input":
        raise
    from Edward.pernav_bag_input import validate_bag_input
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import skimage as ski


log_file = None


def log_print(*values, **kwargs):
    """Print diagnostics to the terminal and the active run log."""
    print(*values, **kwargs)
    if log_file is not None:
        print(*values, file=log_file, **kwargs)
        log_file.flush()




# %%########################################################################################
################################### HELPER FUNCTIONS ######################################
###########################################################################################

# Timestamp parsing
def timestamp_nanoseconds(value):
    """Convert finite decimal seconds to an integer number of nanoseconds.

    Decimal strings avoid the rounding introduced by large Unix-time floats.
    Fractions smaller than one nanosecond are truncated toward zero. Invalid
    values raise argparse.ArgumentTypeError for use in command-line parsing.
    """
    try:
        seconds = Decimal(value)
        if not seconds.is_finite():
            raise ValueError("Timestamp must be finite.")
        return int(seconds * NANOSECONDS)
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("Timestamp must be finite decimal seconds.") from error


def validation_window_bounds(frame_ns, bag_start_ns, bag_end_ns, before_ns, after_ns):
    """Return inclusive validation bounds, clipped to the bag recording."""
    if before_ns < 0 or after_ns < 0:
        raise ValueError("Validation window durations must be nonnegative.")
    if not bag_start_ns <= frame_ns < bag_end_ns:
        raise ValueError("Validation frame must be inside the bag.")
    return max(bag_start_ns, frame_ns - before_ns), min(bag_end_ns - 1, frame_ns + after_ns)


def load_nearest_camera_image(bag_path, topic, target_ns, max_offset_ns):
    """Load the closest compressed image by recording time within the allowed offset."""
    if max_offset_ns < 0:
        raise ValueError("Camera image maximum time offset must be nonnegative.")
    with AnyReader([Path(bag_path)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        connections = [connection for connection in reader.connections if connection.topic == topic]
        if not connections:
            log_print(f"Warning: camera topic {topic} was not found in {bag_path}.")
            return None, None
        if any(connection.msgtype != "sensor_msgs/msg/CompressedImage" for connection in connections):
            raise ValueError(f"Camera topic {topic} must contain CompressedImage messages.")
        if not reader.start_time <= target_ns < reader.end_time:
            raise ValueError("Requested camera time is outside the bag.")
        nearest = None
        for connection, record_time, raw_data in reader.messages(
            connections=connections,
            start=max(reader.start_time, target_ns - max_offset_ns),
            stop=min(reader.end_time, target_ns + max_offset_ns + 1),
        ):
            if nearest is None or abs(record_time - target_ns) < abs(nearest[1] - target_ns):
                nearest = (connection, record_time, raw_data)
        if nearest is None:
            log_print(f"Warning: no {topic} image within {max_offset_ns / NANOSECONDS:.3f} s of the frame.")
            return None, None
        connection, record_time, raw_data = nearest
        message = reader.deserialize(raw_data, connection.msgtype)
        with Image.open(BytesIO(bytes(message.data))) as image:
            return np.asarray(image.convert("RGB")), record_time


# Load and concatenate point clouds in a window
def load_cloud_window(bag_path, end_timestamp_ns, window_duration_ns, time_base):
    """Read point clouds from bag_topic in a window ending at the requested time.

    Times are integer nanoseconds; time_base='relative' measures the requested
    end from the bag start, while other values treat it as an absolute time.
    Convert o_lidar/os_lidar clouds to rearAxle using lidar_pose_topic; other
    frames pass through for downstream validation. The topic's 'lidar' child
    name is treated as an alias for the lidar cloud frame.

    Return (XYZ arrays, frame, record times, bag start, window start, window end).
    Each XYZ array has shape (N, 3); all timestamps use bag recording time.
    """
    bag_path = Path(bag_path)
    if window_duration_ns <= 0:
        raise ValueError("Cloud window duration must be positive.")
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([bag_path], default_typestore=typestore) as reader:
        connections = [connection for connection in reader.connections if connection.topic == bag_topic]
        if not connections:
            raise ValueError(f"Topic {bag_topic} was not found in {bag_path}.")
        if any(connection.msgtype != "sensor_msgs/msg/PointCloud2" for connection in connections):
            raise ValueError(f"Topic {bag_topic} is not a sensor_msgs/msg/PointCloud2 topic.")
        window_end_ns = end_timestamp_ns + reader.start_time if time_base == "relative" else end_timestamp_ns
        if not reader.start_time <= window_end_ns < reader.end_time:
            duration = (reader.end_time - reader.start_time) / NANOSECONDS
            raise ValueError(f"Window end is outside the bag (duration: {duration:.3f} s).")

        window_start_ns = max(reader.start_time, window_end_ns - window_duration_ns)
        # Reader stop times are exclusive; include records exactly at the window end.
        window_stop_ns = min(reader.end_time, window_end_ns + 1)
        xyz_parts = []
        record_times = []
        cloud_frame = None
        for connection, record_ns, raw_data in reader.messages(
            connections=connections, start=window_start_ns, stop=window_stop_ns
        ):
            cloud = reader.deserialize(raw_data, connection.msgtype)
            if cloud_frame is None:
                cloud_frame = cloud.header.frame_id
            elif cloud.header.frame_id != cloud_frame:
                raise ValueError("Point clouds in the selected window use different frames.")
            xyz_parts.append(cloud_xyz(cloud))
            record_times.append(record_ns)

        if not xyz_parts:
            raise ValueError(
                f"Topic {bag_topic} contains no point clouds in the selected window."
            )
        if cloud_frame in ("o_lidar", "os_lidar"):
            lidar_connections = [
                connection for connection in reader.connections
                if connection.topic == lidar_pose_topic
            ]
            if not lidar_connections:
                raise ValueError(f"Topic {lidar_pose_topic} is required for {cloud_frame} clouds.")
            if any(connection.msgtype != "geometry_msgs/msg/TransformStamped" for connection in lidar_connections):
                raise ValueError(f"Topic {lidar_pose_topic} must contain TransformStamped messages.")
            lidar_poses = []
            lidar_times = []
            # Include earlier calibration records, even outside the cloud window.
            for connection, record_ns, raw_data in reader.messages(
                connections=lidar_connections, stop=max(record_times) + 1
            ):
                pose = reader.deserialize(raw_data, connection.msgtype)
                if pose.header.frame_id != "rearAxle" or pose.child_frame_id not in (cloud_frame, "lidar"):
                    raise ValueError(
                        f"Expected lidar transform from {cloud_frame} (or lidar) to rearAxle, got "
                        f"{pose.child_frame_id!r} to {pose.header.frame_id!r}."
                    )
                rotation = pose.transform.rotation
                # Pre-multiply XYZW by a 180-degree rearAxle-Z rotation; keep translation.
                rotation.x, rotation.y, rotation.z, rotation.w = (
                    -rotation.y, rotation.x, rotation.w, -rotation.z
                )
                lidar_poses.append(pose)
                lidar_times.append(record_ns)
            for index, record_ns in enumerate(record_times):
                # Unlike GNSS selection below, an extrinsic at the same time is valid.
                pose_index = int(np.searchsorted(lidar_times, record_ns, side="right")) - 1
                if pose_index < 0:
                    raise ValueError(f"No lidar-to-rearAxle pose is available at cloud timestamp {record_ns}.")
                xyz_parts[index] = transform_points(xyz_parts[index], lidar_poses[pose_index].transform)
            cloud_frame = "rearAxle"
        return xyz_parts, cloud_frame, record_times, reader.start_time, reader.end_time, window_start_ns, window_end_ns


# Load all GNSS poses in a bounded window
def load_gnss_window(bag_path, window_start_ns, window_end_ns, topic):
    """Read rear-axle-to-world transforms from the requested pose topic.

    Bounds are inclusive absolute bag recording times in nanoseconds. Return
    a pose list and matching sorted int64 timestamps. The selected topic may
    contain rearAxleGNSS or rearAxleKF transforms; this function does not fuse
    them or interpolate poses. No records outside the window are loaded.
    """
    bag_path = Path(bag_path)
    with AnyReader([bag_path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        connections = [connection for connection in reader.connections if connection.topic == topic]
        if not connections:
            raise ValueError(f"Topic {topic} was not found in {bag_path}.")
        if any(connection.msgtype != "geometry_msgs/msg/TransformStamped" for connection in connections):
            raise ValueError(f"Topic {topic} must contain TransformStamped messages.")
        if not reader.start_time <= window_start_ns <= window_end_ns < reader.end_time:
            raise ValueError("GNSS search window is outside the bag or has invalid bounds.")
        poses = []
        record_times = []
        for connection, record_time, raw_data in reader.messages(
            connections=connections, start=window_start_ns, stop=window_end_ns + 1
        ):
            pose = reader.deserialize(raw_data, connection.msgtype)
            if pose.header.frame_id != "world" or (pose.child_frame_id != "rearAxleGNSS" and pose.child_frame_id != "rearAxleKF"):
                log_print(f"Unexpected GNSS transform: {pose.header.frame_id} -> {pose.child_frame_id}")
                raise ValueError("Expected GNSS transforms from rearAxleGNSS or rearAxleKF to world.")
            translation = pose.transform.translation
            if not np.isfinite([translation.x, translation.y, translation.z]).all():
                raise ValueError("GNSS pose position is not finite.")
            poses.append(pose)
            record_times.append(record_time)
        if not poses:
            raise ValueError(f"Topic {topic} contains no messages in the requested pose window.")
        order = np.argsort(record_times)
        return [poses[index] for index in order], np.asarray(record_times, dtype=np.int64)[order]


# Load the latest valid end-of-row locations at or before the frame time
def load_latest_valid_end_of_row(bag_path, target_ns):
    """Return the latest past PoseArray containing a finite position.

    Return (positions (N, 3), record time, XYZW quaternions (N, 4)).
    If no valid past message exists, return empty arrays and a None record time.
    These are the recorded GNSS-based poses, with no KF correction or age limit.
    """
    bag_path = Path(bag_path)
    with AnyReader([bag_path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        connections = [connection for connection in reader.connections if connection.topic == end_of_row_topic]
        if not connections:
            raise ValueError(f"Topic {end_of_row_topic} was not found in {bag_path}.")
        if any(connection.msgtype != "geometry_msgs/msg/PoseArray" for connection in connections):
            raise ValueError(f"Topic {end_of_row_topic} must contain PoseArray messages.")
        if not reader.start_time <= target_ns < reader.end_time:
            raise ValueError("Requested end-of-row time is outside the bag.")
        window_ns = NANOSECONDS // 4
        stop_ns = target_ns + 1
        while True:
            start_ns = max(reader.start_time, target_ns - window_ns)
            records = sorted(
                reader.messages(connections=connections, start=start_ns, stop=stop_ns),
                key=lambda record: record[1],
                reverse=True,
            )
            for connection, record_time, raw_data in records:
                message = reader.deserialize(raw_data, connection.msgtype)
                positions, orientations = end_of_row_arrays(message)
                if len(positions):
                    return positions, record_time, orientations
            if start_ns == reader.start_time:
                return np.empty((0, 3)), None, np.empty((0, 4))
            stop_ns = start_ns
            window_ns *= 2


def end_of_row_arrays(message):
    """Decode a world-frame PoseArray into positions and XYZW quaternions.

    Return float arrays of shape (N, 3) and (N, 4). Drop poses with nonfinite
    positions from both arrays to preserve alignment. Quaternion validity
    is checked later when segmentation needs the poses' local X-axes.
    """
    if message.header.frame_id != "world":
        raise ValueError(f"Expected end-of-row frame world, got {message.header.frame_id!r}.")
    positions = np.asarray([
        [pose.position.x, pose.position.y, pose.position.z] for pose in message.poses
    ], dtype=float).reshape(-1, 3)
    orientations = np.asarray([
        [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        for pose in message.poses
    ], dtype=float).reshape(-1, 4)
    finite = np.isfinite(positions).all(axis=1)
    return positions[finite], orientations[finite]


def cloud_in_world(xyz, cloud_frame, gnss_pose):
    """Place rearAxle XYZ points in world using the supplied rear-axle pose.

    xyz is an (N, 3) array in metres. Lidar-frame input must already have been
    converted by load_cloud_window. Return a new array; do not modify xyz.
    Pose timestamp selection is the responsibility of cloud_window_in_world.
    """
    if cloud_frame != "rearAxle":
        raise ValueError(f"Expected cloud frame rearAxle, got {cloud_frame!r}.")
    return transform_points(xyz, gnss_pose.transform)


def transform_points(xyz, transform):
    """Apply a ROS rotation and translation to an (N, 3) XYZ array.

    The transform maps source coordinates into destination coordinates.
    Normalize its XYZW quaternion and compute p_destination = R p_source + t.
    Coordinates are stored as row vectors, so the array operation uses R.T.
    Reject zero/nonfinite quaternions and nonfinite translations.
    """
    rotation = transform.rotation
    quaternion = np.array([rotation.x, rotation.y, rotation.z, rotation.w], dtype=float)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Transform has an invalid rotation quaternion.")
    vector = quaternion[:3] / norm
    scalar = quaternion[3] / norm
    # The skew-symmetric matrix implements the quaternion vector's cross product.
    cross_matrix = np.array([
        [0, -vector[2], vector[1]],
        [vector[2], 0, -vector[0]],
        [-vector[1], vector[0], 0],
    ])
    rotation_matrix = np.eye(3) + 2 * scalar * cross_matrix + 2 * cross_matrix @ cross_matrix
    translation = transform.translation
    if not np.isfinite([translation.x, translation.y, translation.z]).all():
        raise ValueError("Transform position is not finite.")
    return xyz @ rotation_matrix.T + [translation.x, translation.y, translation.z]


def cloud_window_in_world(pointclouds, cloud_record_times, cloud_frame, gnss_poses, gnss_record_times):
    """Transform and concatenate clouds using preceding rear-axle world poses.

    Cloud arrays and recording times must be aligned; pose times must be
    sorted. Select the last supplied pose strictly before each cloud, with
    no interpolation or future-pose fallback. An exact timestamp match is
    deliberately not eligible. Raise ValueError if no preceding pose exists.
    Return stacked world XYZ and one selected pose timestamp per cloud.
    """
    if len(pointclouds) != len(cloud_record_times):
        raise ValueError("Each point cloud must have one recording timestamp.")
    if not gnss_poses or len(gnss_poses) != len(gnss_record_times):
        raise ValueError("GNSS poses and recording timestamps must be nonempty and aligned.")
    gnss_record_times = np.asarray(gnss_record_times, dtype=np.int64)
    if np.any(gnss_record_times[1:] < gnss_record_times[:-1]):
        raise ValueError("GNSS recording timestamps must be sorted in ascending order.")
    world_clouds = []
    selected_gnss_times = []
    for points, cloud_time in zip(pointclouds, cloud_record_times):
        pose_index = int(np.searchsorted(gnss_record_times, cloud_time, side="left")) - 1
        if pose_index < 0:
            raise ValueError(f"No GNSS pose is available strictly before cloud timestamp {cloud_time}.")
        world_clouds.append(cloud_in_world(points, cloud_frame, gnss_poses[pose_index]))
        selected_gnss_times.append(gnss_record_times[pose_index])
    return np.vstack(world_clouds), np.asarray(selected_gnss_times, dtype=np.int64)


def midpoints_between_points(points):
    """Return XYZ midpoints between consecutive input points, in input order.

    The points are not sorted here: neighboring entries must already describe
    neighboring row ends. Fewer than two points produce an empty (0, 3) array.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) < 2:
        return np.empty((0, 3), dtype=float)
    return (points[:-1] + points[1:]) / 2


# Decode PointCloud2 coordinates
def cloud_xyz(cloud):
    """Decode finite XYZ coordinates from a ROS PointCloud2 without ROS installed.

    Use the message's scalar field types, byte order, field offsets and row/
    point strides rather than assuming tightly packed float32 coordinates.
    Flatten organized clouds into an (N, 3) array in the original cloud frame
    and discard points with NaN or infinite coordinates. Ignore other fields.
    """
    field_types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    fields = {field.name: field for field in cloud.fields}
    formats = []
    offsets = []
    for name in ("x", "y", "z"):
        field = fields.get(name)
        if field is None or field.count != 1 or field.datatype not in field_types:
            raise ValueError(f"Point cloud needs a supported scalar '{name}' field.")
        byte_order = ">" if cloud.is_bigendian else "<"
        formats.append(np.dtype(byte_order + field_types[field.datatype]))
        offsets.append(field.offset)
    if cloud.width == 0 or cloud.height == 0:
        raise ValueError("Selected point cloud is empty.")
    dtype = np.dtype({
        "names": ["x", "y", "z"],
        "formats": formats,
        "offsets": offsets,
        "itemsize": cloud.point_step,
    })
    # Explicit strides preserve padding between points and organized-cloud rows.
    points = np.ndarray(
        shape=(cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    xyz = np.column_stack([points[name].reshape(-1) for name in ("x", "y", "z")])
    return xyz[np.isfinite(xyz).all(axis=1)]


def chassis_exclusion_outline(pose, x_min, x_max, y_min, y_max):
    """Transform the closed rear-axle XY exclusion rectangle into world XYZ."""
    corners = np.array([
        [x_min, y_min, 0.0], [x_max, y_min, 0.0], [x_max, y_max, 0.0],
        [x_min, y_max, 0.0], [x_min, y_min, 0.0],
    ])
    return cloud_in_world(corners, "rearAxle", pose)


def exclude_chassis_points(points, outline):
    """Remove points at any height inside the displayed world XY footprint."""
    origin = outline[0, :2]
    basis = np.column_stack((outline[1, :2] - origin, outline[3, :2] - origin))
    if not np.isfinite(basis).all() or abs(np.linalg.det(basis)) < 1e-12:
        raise ValueError("Chassis exclusion rectangle has a degenerate world XY footprint.")
    coordinates = np.linalg.solve(basis, (points[:, :2] - origin).T).T
    inside = np.all((coordinates >= -1e-12) & (coordinates <= 1 + 1e-12), axis=1)
    return points[~inside]



# Maximum cloud distance onto the headland [m].
MAX_DISTANCE_AFTER_END_OF_ROW = 2.0

# Segment a cloud along the end-of-row poses' local X-axes
def segment_cloud_by_end_of_row_x(xyz_world, end_of_row_xyz, orientations, max_distance_after_end_of_row=MAX_DISTANCE_AFTER_END_OF_ROW):
    """Split XY into bands, clipping after the interpolated end-of-row line.

    The limit is in metres along positive local X. Excluded points get ID -1
    and are omitted from segments. Without end-of-row poses, no limit is applied.

    Inputs use world XYZ and aligned XYZW orientations. Project local X-axes
    into XY and require parallel row directions. Return (segment arrays,
    per-point IDs, sorted cross-row boundaries, XY origin, XY row direction).
    Z is preserved but does not affect band assignment or the headland cutoff.
    """
    if not np.isfinite(max_distance_after_end_of_row) or max_distance_after_end_of_row < 0:
        raise ValueError("Maximum distance after end-of-row must be finite and nonnegative.")
    if not len(end_of_row_xyz):
        return [xyz_world.copy()], np.zeros(len(xyz_world), dtype=int), np.empty(0), np.zeros(2), np.array([1., 0.])
    norms = np.linalg.norm(orientations, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("End-of-row poses have invalid rotation quaternions.")
    quaternions = orientations / norms[:, None]
    quat_x, quat_y, quat_z, quat_w = quaternions.T
    # Only the first rotation-matrix column is needed: the local X-axis in world.
    directions = np.column_stack((
        1 - 2 * (quat_y**2 + quat_z**2),
        2 * (quat_x * quat_y + quat_w * quat_z),
    ))
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("End-of-row local X-axis cannot be projected onto the XY plot.")
    directions = directions / lengths[:, None]
    direction = directions[0]
    if not np.allclose(np.abs(directions @ direction), 1., atol=1e-5, rtol=0):
        raise ValueError("End-of-row local X-axes must be parallel to define segmentation bands.")
    origin = end_of_row_xyz[0, :2]
    normal = np.array([-direction[1], direction[0]])
    # Row ends define boundaries across rows; their X-axes run along the rows.
    boundaries, boundary_indices = np.unique(
        (end_of_row_xyz[:, :2] - origin) @ normal, return_index=True
    )
    across_row = (xyz_world[:, :2] - origin) @ normal
    segment_ids = np.searchsorted(boundaries, across_row, side="right")
    along_row = (xyz_world[:, :2] - origin) @ direction
    end_of_row_along = (end_of_row_xyz[boundary_indices, :2] - origin) @ direction
    # Interpolation follows staggered row ends rather than imposing a flat cutoff.
    cutoff = np.interp(across_row, boundaries, end_of_row_along) + max_distance_after_end_of_row
    segment_ids[along_row > cutoff] = -1
    segments = [xyz_world[segment_ids == index] for index in range(len(boundaries) + 1)]
    return segments, segment_ids, boundaries, origin, direction


def extend_end_of_row_points(
    xyz_world, end_of_row_xyz, orientations, max_extension_distance=10.0
):
    """Extend toward the cloud, at most max_extension_distance metres across each edge.

    Keep the edge pair's spacing; omit any new pose that would exceed the limit.
    Sort existing world poses across the rows, extrapolate XYZ using the first
    and last pair, and copy each edge's quaternion to its new poses. Return
    aligned position/orientation arrays. With fewer than two row ends or an
    empty cloud, return copies of the inputs without extrapolating.
    """
    if not np.isfinite(max_extension_distance) or max_extension_distance < 0:
        raise ValueError("Maximum end-of-row extension distance must be finite and nonnegative.")
    if len(end_of_row_xyz) < 2 or not len(xyz_world):
        return end_of_row_xyz.copy(), orientations.copy()
    _, _, _, origin, direction = segment_cloud_by_end_of_row_x(
        np.empty((0, 3)), end_of_row_xyz, orientations
    )
    normal = np.array([-direction[1], direction[0]])
    offsets = (end_of_row_xyz[:, :2] - origin) @ normal
    order = np.argsort(offsets, kind="stable")
    points = end_of_row_xyz[order]
    rotations = orientations[order]
    offsets = offsets[order]
    spacing = np.diff(offsets)
    if np.any(spacing <= 1e-8):
        raise ValueError("End-of-row points need distinct cross-row positions for extrapolation.")
    cloud_offsets = (xyz_world[:, :2] - origin) @ normal
    # Ceil covers the cloud extent; floor enforces the hard extension-distance cap.
    before_count = max(0, int(np.ceil((offsets[0] - cloud_offsets.min()) / spacing[0])))
    after_count = max(0, int(np.ceil((cloud_offsets.max() - offsets[-1]) / spacing[-1])))
    before_count = min(before_count, int(np.floor(max_extension_distance / spacing[0])))
    after_count = min(after_count, int(np.floor(max_extension_distance / spacing[-1])))
    before = points[0] - np.arange(before_count, 0, -1)[:, None] * (points[1] - points[0])
    after = points[-1] + np.arange(1, after_count + 1)[:, None] * (points[-1] - points[-2])
    return (
        np.vstack((before, points, after)),
        np.vstack((
            np.repeat(rotations[:1], before_count, axis=0),
            rotations,
            np.repeat(rotations[-1:], after_count, axis=0),
        )),
    )


def find_segment_starts_nearest_to_gnss(
    segments, common_heading, gnss_position, min_neighbor_points, neighbor_radius
):
    """Find a supported row start by scanning inward from the GNSS-facing end.

    For each nonempty segment, choose the heading-extreme endpoint nearest
    GNSS in XY, then scan inward until a point has min_neighbor_points within
    neighbor_radius metres. The point itself is not counted as a neighbor.
    If none qualify, use the densest point, breaking ties by inward order.

    Return (segment index, XYZ point, neighbor count, density passed) tuples.
    Heading and neighbor distances use XY; preserve the selected point's Z.
    """
    heading = np.asarray(common_heading, dtype=float)
    heading_norm = np.linalg.norm(heading)
    if heading.shape != (2,) or not np.isfinite(heading_norm) or heading_norm == 0:
        raise ValueError("Common heading must be a finite, nonzero XY direction.")
    heading = heading / heading_norm
    if not isinstance(min_neighbor_points, (int, np.integer)) or min_neighbor_points < 0:
        raise ValueError("Minimum neighbor count must be a nonnegative integer.")
    if not np.isfinite(neighbor_radius) or neighbor_radius <= 0:
        raise ValueError("Neighbor radius must be finite and positive.")
    gnss_xy = np.asarray(gnss_position, dtype=float)[:2]
    if gnss_xy.shape != (2,) or not np.isfinite(gnss_xy).all():
        raise ValueError("GNSS position must contain finite XY coordinates.")

    starts = []
    for segment_index, segment in enumerate(segments):
        if not len(segment):
            continue
        points = np.asarray(segment, dtype=float)
        along_heading = (points[:, :2] - gnss_xy) @ heading
        endpoint_indices = (np.argmin(along_heading), np.argmax(along_heading))
        point_tree = cKDTree(points[:, :2])
        # Choose between along-row endpoints, not the globally nearest cloud point.
        endpoint_index = min(
            endpoint_indices,
            key=lambda index: np.linalg.norm(points[index, :2] - gnss_xy),
        )
        neighbor_counts = np.asarray(
            point_tree.query_ball_point(points[:, :2], neighbor_radius, return_length=True)
        ) - 1
        heading_step = 1 if endpoint_index == endpoint_indices[0] else -1
        inward_distance = (along_heading - along_heading[endpoint_index]) * heading_step
        candidate_order = np.argsort(inward_distance, kind="stable")
        supported_candidates = candidate_order[
            neighbor_counts[candidate_order] >= min_neighbor_points
        ]
        if len(supported_candidates):
            start_index = supported_candidates[0]
            meets_density = True
        else:
            start_index = candidate_order[np.argmax(neighbor_counts[candidate_order])]
            meets_density = False
        neighbor_count = int(neighbor_counts[start_index])
        start = points[start_index]
        starts.append((segment_index, start.copy(), neighbor_count, meets_density))

    return starts


def project_segment_starts_onto_fit_lines(segment_starts, fits):
    """Project start XY onto the finite fitted line segment for the same row.

    Clamp projections to the displayed endpoints, rather than extending the
    line indefinitely. Preserve Z, neighbor counts and density flags. fits
    is indexed by segment ID; omit starts whose corresponding fit is None.
    """
    projected_starts = []
    for segment_index, start, neighbor_count, meets_density in segment_starts:
        fit = fits[segment_index]
        if fit is None:
            continue
        line_start, line_end = fit["line_xy"]
        line_vector = line_end - line_start
        length_squared = np.dot(line_vector, line_vector)
        fraction = (
            np.clip(np.dot(start[:2] - line_start, line_vector) / length_squared, 0., 1.)
            if length_squared > 0 else 0.
        )
        projected_start = start.copy()
        projected_start[:2] = line_start + fraction * line_vector
        projected_starts.append(
            (segment_index, projected_start, neighbor_count, meets_density)
        )
    return projected_starts


def lidar_fov_geometry(gnss_position, gnss_heading, fov_angle_deg=120.0):
    """Construct a simplified horizontal LiDAR field of view in world XY.

    gnss_position supplies x/y in metres and gnss_heading is in radians.
    Return the origin 1 m forward of GNSS and two unit boundary directions
    at +/- half fov_angle_deg. This fixed plotting/filtering geometry does
    not derive its offset or orientation from the recorded lidar extrinsic.
    """
    if not np.isfinite(fov_angle_deg) or not 0 < fov_angle_deg < 360:
        raise ValueError("LiDAR FOV angle must be finite and strictly between 0 and 360 degrees.")
    if not np.isfinite([gnss_position.x, gnss_position.y, gnss_heading]).all():
        raise ValueError("LiDAR geometry requires finite GNSS XY coordinates and heading.")
    origin = np.array([gnss_position.x, gnss_position.y]) + np.array([
        np.cos(gnss_heading), np.sin(gnss_heading)
    ])
    angles = gnss_heading + np.deg2rad([-fov_angle_deg / 2, fov_angle_deg / 2])
    return origin, np.column_stack((np.cos(angles), np.sin(angles)))


def distances_to_fov_rays(points_xy, origin, rays):
    """Return each XY point's distance to the nearer forward FOV boundary ray.

    points_xy has shape (N, 2), origin is (2,), and rays contains two unit
    directions. Clamp negative along-ray projections to the origin, so points
    behind a ray are measured to its endpoint, not its backward extension.
    """
    relative = points_xy - origin
    along = np.maximum(relative @ rays.T, 0.0)
    residuals = relative[:, None, :] - along[:, :, None] * rays[None, :, :]
    return np.linalg.norm(residuals, axis=2).min(axis=1)


def exclude_segments_near_lidar_fov(
    segments, segment_ids, gnss_position, gnss_heading, distance=0.5, fov_angle_deg=120.0
):
    """Empty entire segments with any point within distance metres of either FOV ray.

    Test original segment points, including outside-FOV points. Preserve segment
    indices; mark all excluded points with ID -1 for plotting.
    Return (filtered segment list, copied point IDs, excluded segment IDs).
    Empty arrays retain their original segment slots so fits and starts can
    continue to use the same segment indices. Input arrays are not modified.
    """
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("Segment FOV exclusion distance must be finite and nonnegative.")
    origin, rays = lidar_fov_geometry(gnss_position, gnss_heading, fov_angle_deg)
    filtered = list(segments)
    ids = segment_ids.copy()
    excluded = []
    for index, segment in enumerate(segments):
        if not len(segment):
            continue
        if not np.isfinite(segment[:, :2]).all():
            raise ValueError("Segment points must contain finite XY coordinates.")
        if np.any(distances_to_fov_rays(segment[:, :2], origin, rays) <= distance):
            filtered[index] = segment[:0].copy()
            ids[segment_ids == index] = -1
            excluded.append(index)
    return filtered, ids, tuple(excluded)


def filter_starts_away_from_lidar_fov(
    segment_starts, gnss_position, gnss_heading, margin_fov_distance=0.5, fov_angle_deg=120.0
):
    """Keep starts inside the configured FOV with clearance from both boundary rays.

    Distances use half-lines, not their backward extensions or plot-clipped
    segments. Starts exactly at the minimum distance are retained.
    Applies equally to density-passing starts and densest-point fallbacks.
    Use world XY positions and a GNSS heading in radians; Z does not participate.
    Return the surviving start tuples in their original order, without changing
    their point coordinates or density metadata.
    """
    if not np.isfinite(margin_fov_distance) or margin_fov_distance < 0:
        raise ValueError("Minimum FOV boundary distance must be finite and nonnegative.")
    origin, rays = lidar_fov_geometry(gnss_position, gnss_heading, fov_angle_deg)
    if not segment_starts:
        return []
    points = np.asarray([entry[1][:2] for entry in segment_starts], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Segment starts must contain finite XY coordinates.")
    relative = points - origin
    forward = np.array([np.cos(gnss_heading), np.sin(gnss_heading)])
    left = np.array([-forward[1], forward[0]])
    relative_angles = np.arctan2(relative @ left, relative @ forward)
    inside_fov = np.abs(relative_angles) <= np.deg2rad(fov_angle_deg / 2)
    distances = distances_to_fov_rays(points, origin, rays)
    keep = inside_fov & (distances >= margin_fov_distance)
    return [entry for entry, retain in zip(segment_starts, keep) if retain]


def filter_starts_near_end_of_row(segment_starts, end_of_row_xyz, max_distance=2.0):
    """Keep starts within max_distance metres in XY of any end-of-row point.

    Query nearest discrete row-end locations, including any extrapolated
    points supplied by the caller; do not measure distance to connecting
    lines. Keep starts exactly on the distance limit and preserve tuple order.
    """
    if not np.isfinite(max_distance) or max_distance < 0:
        raise ValueError("Maximum start-to-end-of-row distance must be finite and nonnegative.")
    if not segment_starts:
        return []
    end_of_row_xy = np.asarray(end_of_row_xyz, dtype=float).reshape(-1, 3)[:, :2]
    if not len(end_of_row_xy) or not np.isfinite(end_of_row_xy).all():
        raise ValueError("Start distance filtering requires finite, nonempty end-of-row points.")
    start_xy = np.asarray([entry[1][:2] for entry in segment_starts], dtype=float)
    if not np.isfinite(start_xy).all():
        raise ValueError("Segment starts must contain finite XY coordinates.")
    distances, _ = cKDTree(end_of_row_xy).query(start_xy)
    return [entry for entry, distance in zip(segment_starts, distances) if distance <= max_distance]




def fit_end_of_row_line(end_of_row_xyz, row_direction):
    """Fit the recorded EOR points in XY and orient the line across the rows."""
    points = np.asarray(end_of_row_xyz, dtype=float).reshape(-1, 3)[:, :2]
    if len(points) < 2:
        return None
    if not np.isfinite(points).all():
        raise ValueError("End-of-row points must be finite.")
    center = points.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(points - center, full_matrices=False)
    if singular_values[0] < 1e-8 or np.isclose(singular_values[0], singular_values[1]):
        return None
    direction = axes[0]
    normal = np.array([-row_direction[1], row_direction[0]])
    across = np.dot(direction, normal)
    if across < -1e-12 or (abs(across) <= 1e-12 and np.dot(direction, row_direction) < 0):
        direction = -direction
    projections = (points - center) @ direction
    angle = np.arctan2(
        row_direction[0] * direction[1] - row_direction[1] * direction[0],
        np.dot(row_direction, direction),
    )
    return {
        "line_xy": center + np.array([projections.min(), projections.max()])[:, None] * direction,
        "angle_rad": float(angle),
    }


def recorded_eor_spacing(recorded_end_of_row_xyz, row_direction):
    """Return the median and all adjacent recorded EOR spacings in XY, or None."""
    ends = np.asarray(recorded_end_of_row_xyz, dtype=float)
    row_direction = np.asarray(row_direction, dtype=float)
    if len(ends) < 2:
        return None
    if (ends.ndim != 2 or ends.shape[1] < 2 or row_direction.shape != (2,)
            or not np.isfinite(ends).all() or not np.isfinite(row_direction).all()):
        raise ValueError("EOR spacing requires finite EOR points and row direction.")
    row_norm = np.linalg.norm(row_direction)
    if row_norm <= 1e-8:
        raise ValueError("EOR spacing requires a nonzero row direction.")
    normal = np.array([-row_direction[1], row_direction[0]]) / row_norm
    order = np.argsort(ends[:, :2] @ normal, kind="stable")
    spacings = np.linalg.norm(np.diff(ends[order, :2], axis=0), axis=1)
    if np.any(spacings <= 1e-8):
        raise ValueError("Recorded EOR points must have distinct adjacent XY positions.")
    return float(np.median(spacings)), spacings


def trajectory_row_entry(path, eor_line, eor_direction, tangent_half_length=1.0):
    """Find where the trajectory enters the rows across the fitted recorded EOR line.

    Return the XY crossing and the unit travel direction there, measured over
    +/- tangent_half_length metres of path. If the path never enters across the
    line, use its vertex nearest the line and orient the direction into the rows.
    """
    points = np.asarray(path, dtype=float)
    if eor_line is None or len(points) < 2:
        return None
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Trajectory must contain finite XY coordinates.")
    line = np.asarray(eor_line["line_xy"], dtype=float)
    eor_direction = np.asarray(eor_direction, dtype=float)
    vector = line[1] - line[0]
    vector_norm, eor_norm = np.linalg.norm(vector), np.linalg.norm(eor_direction)
    if vector_norm <= 1e-8 or eor_norm <= 1e-8:
        return None
    into_rows = -eor_direction / eor_norm
    normal = np.array([-vector[1], vector[0]]) / vector_norm
    if normal @ into_rows < 0:
        normal = -normal
    signed = (points - line[0]) @ normal
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    crossings = np.flatnonzero((signed[:-1] <= 0) & (signed[1:] > 0))
    crossed = bool(len(crossings))
    if crossed:
        index = int(crossings[0])
        fraction = float(-signed[index] / (signed[index + 1] - signed[index]))
    else:
        nearest = int(np.argmin(np.abs(signed)))
        index, fraction = (len(points) - 2, 1.0) if nearest == len(points) - 1 else (nearest, 0.0)
    arc = cumulative[index] + fraction * lengths[index]

    def point_at(distance):
        distance = min(max(distance, 0.0), cumulative[-1])
        return np.array([np.interp(distance, cumulative, points[:, 0]),
                         np.interp(distance, cumulative, points[:, 1])])

    entry_point = point_at(arc)
    direction = point_at(arc + tangent_half_length) - point_at(arc - tangent_half_length)
    if np.linalg.norm(direction) <= 1e-8 and lengths[index] > 1e-8:
        direction = points[index + 1] - points[index]
    direction_norm = np.linalg.norm(direction)
    if direction_norm <= 1e-8:
        return None
    direction = direction / direction_norm
    if not crossed and direction @ into_rows < 0:
        direction = -direction
    return {"point_xy": entry_point, "direction_xy": direction, "crossed": crossed}


def start_side_offsets(segment_starts, row_entry):
    """Return signed lateral start offsets from the trajectory entry (metres, left positive)."""
    if row_entry is None:
        return {}
    point = np.asarray(row_entry["point_xy"], dtype=float)
    direction = np.asarray(row_entry["direction_xy"], dtype=float)
    offsets = {}
    for index, start, _, _ in segment_starts:
        relative = np.asarray(start[:2], dtype=float) - point
        if not np.isfinite(relative).all():
            raise ValueError("Segment starts must contain finite XY coordinates.")
        offsets[index] = float(direction[0] * relative[1] - direction[1] * relative[0])
    return offsets


def closest_starts_each_side(offsets):
    """Return the closest segment indices on the left and right (None if absent)."""
    left = [(offset, index) for index, offset in offsets.items() if offset > 0]
    right = [(-offset, index) for index, offset in offsets.items() if offset < 0]
    return (min(left)[1] if left else None, min(right)[1] if right else None)


def adjacent_start_offsets(offsets, limit):
    """Keep starts within the adjacency limit (metres) of the trajectory; None keeps all."""
    if limit is not None and (not np.isfinite(limit) or limit < 0):
        raise ValueError("Adjacency limit must be finite and nonnegative.")
    return {index: offset for index, offset in offsets.items()
            if limit is None or abs(offset) <= limit}


def select_anchor_segment(tracked_line, segment_starts, offsets, tolerance):
    """Keep the tracked anchor while detectable, else pick the closest side candidate.

    offsets holds only the starts eligible as new candidates (see
    adjacent_start_offsets). tracked_line is the previous anchor's (origin,
    direction); a start belongs to it if its perpendicular distance to that line
    is within tolerance metres. Return (segment index, reason) or (None, None).
    """
    starts = {index: np.asarray(start[:2], dtype=float) for index, start, _, _ in segment_starts}
    if tracked_line is not None and starts:
        origin = np.asarray(tracked_line[0], dtype=float)
        direction = np.asarray(tracked_line[1], dtype=float)
        direction = direction / np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        distance, index = min((abs((start - origin) @ normal), index) for index, start in starts.items())
        if distance <= tolerance:
            return index, "tracked"
    left, right = closest_starts_each_side({i: v for i, v in offsets.items() if i in starts})
    choices = [index for index in (left, right) if index is not None]
    if not choices:
        return None, None
    return min(choices, key=lambda index: (abs(offsets[index]), index)), "closest side"


def eor_angle_sor_line(start, row_fit, eor_line, eor_direction):
    """Create the EOR-angle SOR line through one segment start.

    The segment's common heading is rotated by the recorded EOR line's angle.
    The direction points toward the positive side of the EOR local X-axis normal.
    """
    if row_fit is None or eor_line is None:
        return None
    segment_index, point, _, _ = start
    origin = np.asarray(point, dtype=float)[:2]
    row_direction = np.asarray(row_fit["direction"], dtype=float)
    eor_direction = np.asarray(eor_direction, dtype=float)
    if (not np.isfinite(origin).all() or row_direction.shape != (2,) or eor_direction.shape != (2,)
            or not np.isfinite(row_direction).all() or not np.isfinite(eor_direction).all()):
        raise ValueError("SOR line construction requires finite XY geometry.")
    row_norm, eor_norm = np.linalg.norm(row_direction), np.linalg.norm(eor_direction)
    if row_norm <= 1e-8 or eor_norm <= 1e-8:
        raise ValueError("SOR line construction requires nonzero row and EOR directions.")
    row_direction, eor_direction = row_direction / row_norm, eor_direction / eor_norm
    if np.dot(row_direction, eor_direction) < 0:
        row_direction = -row_direction
    angle = eor_line["angle_rad"]
    cosine, sine = np.cos(angle), np.sin(angle)
    direction = np.array([[cosine, -sine], [sine, cosine]]) @ row_direction
    if np.dot(direction, np.array([-eor_direction[1], eor_direction[0]])) < 0:
        direction = -direction
    return {
        "origin": origin,
        "direction": direction,
        "line_xy": np.array([origin, origin + direction]),
        "anchor_segment_index": segment_index,
        "eor_angle_deg": float(np.degrees(angle)),
    }


def generate_sov_entrances(final_start_line, recorded_end_of_row_xyz, row_direction, extension):
    """Place half-spacing-offset entrances along the SOR line, from its anchor start."""
    if final_start_line is None:
        return None
    spacing_result = recorded_eor_spacing(recorded_end_of_row_xyz, row_direction)
    if spacing_result is None:
        return None
    spacing, spacings = spacing_result
    origin = np.asarray(final_start_line["origin"], dtype=float)
    direction = np.asarray(final_start_line["direction"], dtype=float)
    if (origin.shape != (2,) or direction.shape != (2,) or not np.isfinite(origin).all()
            or not np.isfinite(direction).all() or not np.isfinite(extension) or extension < 0):
        raise ValueError("Entrance placement requires finite SOR geometry and extension.")
    direction_norm = np.linalg.norm(direction)
    if direction_norm <= 1e-8:
        raise ValueError("Entrance placement requires a nondegenerate SOR direction.")
    direction = direction / direction_norm
    first = int(np.ceil((-extension / spacing) - 0.5 - 1e-12))
    last = int(np.floor((extension / spacing) - 0.5 + 1e-12))
    offsets = (np.arange(first, last + 1, dtype=float) + 0.5) * spacing
    return {
        "anchor_segment_index": final_start_line["anchor_segment_index"],
        "anchor_xy": origin,
        "spacing_m": spacing,
        "recorded_adjacent_spacings_m": spacings,
        "offsets_m": offsets,
        "points_xy": origin + offsets[:, None] * direction,
    }


def generate_second_segment_entrances(
    first_entrances, final_start_line, second_fit, second_segment_index, extension
):
    """Place entrances on the SOR line from its crossing with the second segment's fit.

    Offsets use the same half-spacing pattern and covered SOR stretch (+/- extension
    around the anchor) as the anchor's entrances. Return None if the line does not
    cross the fit line.
    """
    if first_entrances is None or final_start_line is None or second_fit is None:
        return None
    origin = np.asarray(final_start_line["origin"], dtype=float)
    direction = np.asarray(final_start_line["direction"], dtype=float)
    fit_origin = np.asarray(second_fit["origin"], dtype=float)
    fit_direction = np.asarray(second_fit["direction"], dtype=float)
    if (origin.shape != (2,) or direction.shape != (2,) or fit_origin.shape != (2,)
            or fit_direction.shape != (2,) or not np.isfinite(origin).all()
            or not np.isfinite(direction).all() or not np.isfinite(fit_origin).all()
            or not np.isfinite(fit_direction).all()):
        raise ValueError("Second-segment entrances require finite SOR and fit geometry.")
    direction_norm, fit_norm = np.linalg.norm(direction), np.linalg.norm(fit_direction)
    if direction_norm <= 1e-8 or fit_norm <= 1e-8:
        raise ValueError("Second-segment entrances require nondegenerate directions.")
    direction, fit_direction = direction / direction_norm, fit_direction / fit_norm
    denominator = direction[0] * fit_direction[1] - direction[1] * fit_direction[0]
    if abs(denominator) <= 1e-8:
        return None
    offset = fit_origin - origin
    along = float((offset[0] * fit_direction[1] - offset[1] * fit_direction[0]) / denominator)
    spacing = first_entrances["spacing_m"]
    first = int(np.ceil(((-extension - along) / spacing) - 0.5 - 1e-12))
    last = int(np.floor(((extension - along) / spacing) - 0.5 + 1e-12))
    offsets = (np.arange(first, last + 1, dtype=float) + 0.5) * spacing
    return {
        "anchor_segment_index": second_segment_index,
        "anchor_xy": origin + along * direction,
        "spacing_m": spacing,
        "recorded_adjacent_spacings_m": first_entrances["recorded_adjacent_spacings_m"],
        "offsets_m": offsets,
        "points_xy": origin + (along + offsets)[:, None] * direction,
        "reference_along_sor_m": along,
    }


def generate_segment_fit_entrances(first_entrances, sor_line, common_fits, fit_count,
                                   extension, valid_start_indices, finite_fit=True):
    """Place EOR-spaced entrances at SOR crossings for fits with valid starts.

    A finite-fit check requires the crossing to lie on the displayed yellow fit
    segment. Fits without density-passing segment starts, parallel or missing
    fits, and crossings outside the fit segment are skipped.
    """
    if first_entrances is None or sor_line is None:
        return {}
    found = {}
    for index, fit in enumerate(common_fits[:fit_count]):
        if fit is None or index not in valid_start_indices:
            continue
        entrances = generate_second_segment_entrances(
            first_entrances, sor_line, fit, index, extension,
        )
        if entrances is None or not len(entrances["points_xy"]):
            continue
        if finite_fit:
            line = np.asarray(fit["line_xy"], dtype=float)
            if line.shape != (2, 2) or not np.isfinite(line).all():
                raise ValueError("Common-heading fit must have finite XY endpoints.")
            vector = line[1] - line[0]
            length_squared = float(vector @ vector)
            if length_squared <= 1e-16:
                continue
            fraction = float((entrances["anchor_xy"] - line[0]) @ vector / length_squared)
            if not -1e-8 <= fraction <= 1 + 1e-8:
                continue
        found[index] = entrances
    return found


def closest_fit_entrances_to_gnss(segment_entrances, gnss_entrance, excluded_indices):
    """Find each remaining segment's nearest orange entrance to the GNSS entrance."""
    if gnss_entrance is None:
        return []
    gnss_xy = np.asarray(gnss_entrance, dtype=float)
    if gnss_xy.shape != (2,) or not np.isfinite(gnss_xy).all():
        raise ValueError("GNSS entrance must have finite XY coordinates.")
    excluded = set(excluded_indices)
    distances = []
    for index, entrances in sorted(segment_entrances.items()):
        if index in excluded:
            continue
        points = np.asarray(entrances["points_xy"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Fit-crossing entrances must have finite XY coordinates.")
        if not len(points):
            continue
        lengths = np.linalg.norm(points - gnss_xy, axis=1)
        nearest = int(np.argmin(lengths))
        distances.append({"segment_index": index, "entrance_index": nearest,
                          "entrance_xy": points[nearest], "distance_m": float(lengths[nearest])})
    return distances


def entrance_row_lines(entrance_points, common_heading, eor_direction, length):
    """Create entrance-to-row line segments, opposite the EOR headland direction."""
    points = np.asarray(entrance_points, dtype=float)
    heading = np.asarray(common_heading, dtype=float)
    eor = np.asarray(eor_direction, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or heading.shape != (2,)
            or eor.shape != (2,) or not np.isfinite(points).all()
            or not np.isfinite(heading).all() or not np.isfinite(eor).all()
            or not np.isfinite(length) or length <= 0):
        raise ValueError("Entrance lines require finite XY coordinates and a positive length.")
    heading_norm, eor_norm = np.linalg.norm(heading), np.linalg.norm(eor)
    if heading_norm <= 1e-8 or eor_norm <= 1e-8:
        raise ValueError("Entrance lines require nonzero row and EOR directions.")
    heading = heading / heading_norm
    alignment = np.dot(heading, eor / eor_norm)
    if abs(alignment) <= 1e-8:
        raise ValueError("Cannot determine the into-row direction from perpendicular headings.")
    if alignment > 0:
        heading = -heading
    return np.stack((points, points + length * heading), axis=1)






def entrance_line_alignment(row_lines, gnss_path):
    """Select the entrance line whose start is nearest the path and match it to the path."""
    if row_lines is None:
        return None
    lines = np.asarray(row_lines, dtype=float)
    path = np.asarray(gnss_path, dtype=float)
    if (lines.ndim != 3 or lines.shape[1:] != (2, 2)
            or path.ndim != 2 or path.shape[1] != 2
            or not np.isfinite(lines).all() or not np.isfinite(path).all()):
        raise ValueError("Entrance lines and trajectory must contain finite XY coordinates.")
    if not len(lines) or not len(path):
        return None
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    if np.any(lengths <= 1e-8):
        raise ValueError("Entrance lines must have nonzero length.")
    starts = path[:-1] if len(path) > 1 else path
    ends = path[1:] if len(path) > 1 else path
    steps = ends - starts
    lengths_sq = np.sum(steps * steps, axis=1)

    def nearest(point):
        offsets = point - starts
        numerator = np.sum(offsets * steps, axis=1)
        fraction = np.clip(np.divide(
            numerator, lengths_sq, out=np.zeros_like(numerator), where=lengths_sq > 0
        ), 0.0, 1.0)
        projections = starts + fraction[:, None] * steps
        distances_sq = np.sum((projections - point) ** 2, axis=1)
        index = int(np.argmin(distances_sq))
        return {
            "position_xy": projections[index].copy(),
            "distance_m": float(np.sqrt(distances_sq[index])),
            "trajectory_segment_index": index,
            "trajectory_fraction": float(fraction[index]),
        }

    start_matches = [nearest(line[0]) for line in lines]
    entrance_index = min(range(len(lines)), key=lambda index: start_matches[index]["distance_m"])
    line = lines[entrance_index]
    start_match = start_matches[entrance_index]
    return {
        "entrance_index": entrance_index,
        "entrance_line_xy": line.copy(),
        "minimum_entrance_point_distance_m": start_match["distance_m"],
        "trajectory_start_match": start_match,
    }


def trajectory_sor_intersection(path, sor_line, reference_xy):
    """Find the trajectory crossing of the infinite SOR line nearest a reference point."""
    if sor_line is None or reference_xy is None:
        return None
    points = np.asarray(path, dtype=float)
    line = np.asarray(sor_line["line_xy"], dtype=float)
    reference = np.asarray(reference_xy, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or line.shape != (2, 2)
            or reference.shape != (2,) or not np.isfinite(points).all()
            or not np.isfinite(line).all() or not np.isfinite(reference).all()):
        raise ValueError("Trajectory, SOR line, and reference must have finite XY coordinates.")
    if len(points) < 2:
        return None
    direction = line[1] - line[0]
    length = np.linalg.norm(direction)
    if length <= 1e-8:
        raise ValueError("SOR line must have nonzero length.")
    normal = np.array([-direction[1], direction[0]]) / length
    signed = (points - line[0]) @ normal
    candidates = []
    for index, (first, second) in enumerate(zip(signed[:-1], signed[1:])):
        if abs(first) <= 1e-10 and abs(second) <= 1e-10:
            continue  # Coincident segment has no unique intersection.
        if first * second > 0:
            continue
        fraction = float(np.clip(first / (first - second), 0.0, 1.0))
        position = points[index] + fraction * (points[index + 1] - points[index])
        candidates.append((float(np.linalg.norm(position - reference)), index, fraction, position))
    if not candidates:
        return None
    _, index, fraction, position = min(candidates, key=lambda candidate: candidate[:2])
    return {"position_xy": position, "trajectory_segment_index": index,
            "trajectory_fraction": fraction}


def distance_along_path_xy(path, start_index, match):
    """Return the XY arc length along path between a vertex and an interpolated match."""
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Path distance requires finite XY coordinates.")
    if not 0 <= start_index < len(points):
        raise ValueError("Path start index is outside the trajectory.")
    segment_index = match["trajectory_segment_index"]
    fraction = match["trajectory_fraction"]
    if len(points) == 1:
        return 0.0, points.copy()
    if not 0 <= segment_index < len(points) - 1 or not 0.0 <= fraction <= 1.0:
        raise ValueError("Trajectory match is outside the trajectory.")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    match_distance = cumulative[segment_index] + fraction * lengths[segment_index]
    lower, upper = sorted((cumulative[start_index], match_distance))
    along = [lower]
    along.extend(cumulative[(cumulative > lower) & (cumulative < upper)])
    along.append(upper)
    route = np.column_stack((
        np.interp(along, cumulative, points[:, 0]),
        np.interp(along, cumulative, points[:, 1]),
    ))
    return float(upper - lower), route


def select_trajectory_into_row(path, entrance_validation, length):
    """Follow the into-row branch of a trajectory from the closest entrance match."""
    if entrance_validation is None:
        return None
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Selected trajectory length must be finite and positive.")
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all():
        raise ValueError("Validation trajectory must contain finite XY coordinates.")
    if len(path) < 2:
        return None

    match = entrance_validation["trajectory_start_match"]
    start = np.asarray(match["position_xy"], dtype=float)
    index = match["trajectory_segment_index"]
    line = entrance_validation["entrance_line_xy"]
    direction = line[1] - line[0]
    direction = direction / np.linalg.norm(direction)
    branches = (path[index + 1:], path[:index + 1][::-1])
    candidates = []
    for branch in branches:
        for point in branch:
            displacement = point - start
            distance = np.linalg.norm(displacement)
            if distance > 1e-8:
                alignment = float(np.dot(displacement / distance, direction))
                if alignment > 1e-8:
                    candidates.append((alignment, branch))
                break
    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if len(candidates) > 1 and abs(candidates[0][0] - candidates[1][0]) <= 1e-8:
        return None

    points = [start]
    traveled = 0.0
    for point in candidates[0][1]:
        displacement = point - points[-1]
        distance = np.linalg.norm(displacement)
        if distance <= 1e-8:
            continue
        remaining = length - traveled
        if distance >= remaining:
            points.append(points[-1] + displacement * (remaining / distance))
            traveled = length
            break
        points.append(point)
        traveled += distance
    return {"points_xy": np.asarray(points), "length_m": traveled}


def fit_selected_trajectory_line(selected_trajectory):
    """Fit a finite XY line minimizing squared perpendicular point distances."""
    if selected_trajectory is None:
        return None
    points = np.asarray(selected_trajectory["points_xy"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Selected trajectory must contain finite XY coordinates.")
    if len(points) < 2:
        return None
    origin = points.mean(axis=0)
    centered = points - origin
    _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
    if singular_values[0] <= 1e-8 or np.isclose(
        singular_values[0], singular_values[1], rtol=1e-8, atol=1e-12
    ):
        return None
    direction = axes[0]
    projections = centered @ direction
    return origin + np.array([projections.min(), projections.max()])[:, None] * direction


def trajectory_common_heading_angle(trajectory_fit, common_fits, fit_count):
    """Return the smaller XY line angle to the first valid common-heading fit."""
    if trajectory_fit is None:
        return None
    trajectory_direction = np.asarray(trajectory_fit[1] - trajectory_fit[0], dtype=float)
    trajectory_length = np.linalg.norm(trajectory_direction)
    if trajectory_length <= 1e-8:
        return None
    trajectory_direction /= trajectory_length
    for index, fit in enumerate(common_fits[:fit_count]):
        if fit is None:
            continue
        direction = np.asarray(fit["direction"][:2], dtype=float)
        length = np.linalg.norm(direction)
        if length <= 1e-8:
            continue
        direction /= length
        dot = abs(float(np.dot(trajectory_direction, direction)))
        cross = abs(float(np.linalg.det(np.stack((trajectory_direction, direction)))))
        return {"segment_index": index, "angle_deg": float(np.degrees(np.arctan2(cross, dot)))}
    return None


def entrance_to_trajectory_fit_distance(entrance_validation, trajectory_fit):
    """Find the closest point on the infinite fitted line to the selected entrance."""
    if entrance_validation is None or trajectory_fit is None:
        return None
    entrance = np.asarray(entrance_validation["entrance_line_xy"][0], dtype=float)
    line = np.asarray(trajectory_fit, dtype=float)
    if (entrance.shape != (2,) or line.shape != (2, 2)
            or not np.isfinite(entrance).all() or not np.isfinite(line).all()):
        raise ValueError("Entrance and fitted trajectory must contain finite XY coordinates.")
    direction = line[1] - line[0]
    length_squared = np.dot(direction, direction)
    if length_squared <= 1e-16:
        raise ValueError("Fitted trajectory segment must have nonzero length.")
    fraction = float(np.dot(entrance - line[0], direction) / length_squared)
    closest = line[0] + fraction * direction
    return {
        "distance_m": float(np.linalg.norm(entrance - closest)),
        "entrance_point_xy": entrance,
        "closest_point_xy": closest,
        "fit_line_xy": line,
        "projection_fraction": fraction,
    }


ENTRANCE_SET_KEYS = (
    "entrances", "row_lines", "validation", "gnss_entrance", "rear_axle_distance",
    "route", "selected_trajectory", "trajectory_fit", "fit_distance", "displayed_fit",
    "signed_distances",
)
ENTRANCE_SET_STYLES = {
    "anchor": {"entrance": "deepskyblue", "trajectory": "springgreen", "fit": "dodgerblue",
               "connector": "gold", "marker": "D"},
    "second": {"entrance": "lightgreen", "trajectory": "palegreen", "fit": "salmon",
               "connector": "khaki", "marker": "s"},
}


def evaluate_entrance_set(role, entrances, result, gnss_path, gnss_path_times, bag_start_ns,
                          current_path_index, pose_label, shared=None):
    """Validate one set of path entrances against the trajectory.

    Return the entrance lines, selected entrance alignment, into-row trajectory,
    its least-squares fit, distances and plot geometry. Values are None when the
    set or the corresponding trajectory data is unavailable. If shared is given
    (the anchor set's result), its into-row trajectory, fit, GNSS entrance point
    and rear-axle path distance are reused; only this set's entrance lines,
    selected entrance and distances to that trajectory and fit are computed.
    """
    segment_index = None if entrances is None else entrances["anchor_segment_index"]
    name = f"[{role} path entrances, segment {segment_index}]"
    row_lines = None
    if entrances is not None and len(entrances["points_xy"]):
        row_lines = entrance_row_lines(
            entrances["points_xy"], result["common_fits"][segment_index]["direction"],
            result["direction"], entrance_line_length,
        )
    entrance_validation = entrance_line_alignment(row_lines, gnss_path)
    if shared is None:
        gnss_entrance_match = (
            None if entrance_validation is None
            else trajectory_sor_intersection(
                gnss_path, result["final_start_line_fit"],
                entrance_validation["entrance_line_xy"][0],
            )
        )
        if gnss_entrance_match is not None:
            index = gnss_entrance_match["trajectory_segment_index"]
            fraction = gnss_entrance_match["trajectory_fraction"]
            gnss_entrance_match["interpolated_timestamp_seconds"] = (
                (int(gnss_path_times[index]) - bag_start_ns
                 + fraction * (int(gnss_path_times[index + 1]) - int(gnss_path_times[index])))
                / NANOSECONDS
            )
        gnss_entrance = None if gnss_entrance_match is None else gnss_entrance_match["position_xy"]
        rear_axle_distance, route = None, None
        if gnss_entrance is not None:
            rear_axle_distance, route = distance_along_path_xy(
                gnss_path, current_path_index, gnss_entrance_match
            )
        selected_trajectory = select_trajectory_into_row(
            gnss_path, entrance_validation, selected_trajectory_length
        )
        trajectory_fit = fit_selected_trajectory_line(selected_trajectory)
    else:
        gnss_entrance_match = shared["gnss_entrance_match"]
        gnss_entrance, rear_axle_distance, route = (
            shared["gnss_entrance"], shared["rear_axle_distance"], shared["route"],
        )
        selected_trajectory, trajectory_fit = shared["selected_trajectory"], shared["trajectory_fit"]
    if entrance_validation is not None:
        entrance_validation["gnss_entrance_match"] = gnss_entrance_match
        entrance_validation["entrance_to_gnss_entrance_distance_m"] = (
            None if gnss_entrance is None else float(np.linalg.norm(
                entrance_validation["entrance_line_xy"][0] - gnss_entrance
            ))
        )
    fit_distance = entrance_to_trajectory_fit_distance(entrance_validation, trajectory_fit)
    signed_distances = signed_entrance_plot_distances(
        entrance_validation, selected_trajectory, fit_distance
    )
    if shared is not None:
        displayed_fit = shared["displayed_fit"]
    else:
        displayed_fit = trajectory_fit
        if trajectory_fit is not None and fit_distance is not None:
            fraction = fit_distance["projection_fraction"]
            direction = trajectory_fit[1] - trajectory_fit[0]
            displayed_fit = trajectory_fit[0] + np.array(
                [min(0.0, fraction), max(1.0, fraction)]
            )[:, None] * direction

    if entrances is None:
        log_print(f"{name} unavailable: no anchor/second segment or SOR crossing.")
    else:
        log_print(f"{name} {len(entrances['points_xy'])} entrances; "
                  f"median recorded EOR spacing {entrances['spacing_m']:.3f} m")
    if entrance_validation is None:
        log_print(f"{name} validation against the {pose_label} trajectory unavailable.")
    else:
        match = entrance_validation["trajectory_start_match"]
        index = match["trajectory_segment_index"]
        next_index = min(index + 1, len(gnss_path_times) - 1)
        match["interpolated_timestamp_seconds"] = (
            (int(gnss_path_times[index]) - bag_start_ns
             + match["trajectory_fraction"]
             * (int(gnss_path_times[next_index]) - int(gnss_path_times[index])))
            / NANOSECONDS
        )
        log_print(
            f"{name} selected entrance {entrance_validation['entrance_index']}; "
            f"distance to GNSS entrance "
            f"{entrance_validation['entrance_to_gnss_entrance_distance_m']:.3f} m"
            if gnss_entrance is not None else
            f"{name} selected entrance {entrance_validation['entrance_index']}; "
            "distance to GNSS entrance unavailable"
        )
        if shared is None and rear_axle_distance is not None:
            log_print(f"{name} {pose_label}-to-GNSS-entrance distance along trajectory "
                      f"{rear_axle_distance:.3f} m")
        elif shared is None:
            log_print(f"{name} GNSS entrance unavailable: trajectory does not cross the SOR line.")
        if fit_distance is not None:
            log_print(f"{name} entrance-to-infinite-fitted-trajectory-line distance: "
                      f"{fit_distance['distance_m']:.3f} m")
    return {
        "role": role, "segment_index": segment_index, "label": f"segment {segment_index}",
        "entrances": entrances, "row_lines": row_lines, "validation": entrance_validation,
        "gnss_entrance": gnss_entrance, "gnss_entrance_match": gnss_entrance_match,
        "rear_axle_distance": rear_axle_distance,
        "route": route, "selected_trajectory": selected_trajectory,
        "trajectory_fit": trajectory_fit, "fit_distance": fit_distance,
        "displayed_fit": displayed_fit, "signed_distances": signed_distances,
        "shared_validation": shared is not None,
    }


def plot_trajectory_corridors(axes, xyz_world, fit_lines_xy, spacing_m):
    """Plot cloud points within one EOR spacing of any finite fit line in world XY."""
    points = np.asarray(xyz_world)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("Point cloud must have at least two coordinates per point.")
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("EOR spacing must be finite and positive.")
    inside = np.zeros(len(points), dtype=bool)
    for fit_line in fit_lines_xy:
        line = np.asarray(fit_line, dtype=float)
        if line.shape != (2, 2) or not np.isfinite(line).all():
            raise ValueError("Trajectory fit must have two finite XY endpoints.")
        direction = line[1] - line[0]
        length = np.linalg.norm(direction)
        if length <= 1e-8:
            raise ValueError("Trajectory fit must have distinct endpoints.")
        direction = direction / length
        relative = points[:, :2] - line[0]
        along = relative @ direction
        across = relative @ np.array([-direction[1], direction[0]])
        inside |= (along >= 0) & (along <= length) & (np.abs(across) <= spacing_m)
    axes.scatter(
        points[inside, 0], points[inside, 1], s=4, color="lightgray",
        alpha=0.7, linewidths=0, zorder=1, rasterized=True,
        label=f"Point cloud within {spacing_m:.2f} m of fit (XY)",
    )


def plot_entrance_distance_trend(
    axes, frames, pose_label, time_base, trim_unavailable=False, use_front_distance=False,
    show_fit_lines=True, show_average=False, show_other_segments=False,
    show_average_boundary_width=False,
):
    """Plot both path-entrance sets against frame time or trajectory distance, retaining gaps."""
    times = np.asarray([frame["timestamp_seconds"] for frame in frames], dtype=float)
    if not len(times):
        raise ValueError("Cannot plot entrance distances without any frames.")
    roles = ("Anchor-segment", "Second-segment")
    marker_pairs = (("D", "s"), ("s", "D"))
    entrance_colors = ("deepskyblue", "lightgreen")
    series = []
    for set_index, role in enumerate(roles):
        x_values, trajectory_distances, fit_distances = [], [], []
        for frame in frames:
            sets = frame["path_entrance_sets"]
            entry = sets[set_index] if set_index < len(sets) else None
            validation = None if entry is None else entry["validation"]
            alignment = None if validation is None else validation["entrance_line_alignment"]
            fit = None if validation is None else validation["entrance_to_trajectory_fit"]
            if use_front_distance:
                signed = (None, None) if entry is None else entry["signed_distances_m"]
                trajectory_distances.append(np.nan if signed[0] is None else signed[0])
                fit_distances.append(np.nan if signed[1] is None else signed[1])
                distance = None if entry is None else entry["rear_axle_path_distance_m"]
                x_values.append(np.nan if distance is None else distance)
            else:
                metric = None if alignment is None else alignment.get(
                    "entrance_to_gnss_entrance_distance_m",
                    alignment["minimum_entrance_point_distance_m"],
                )
                trajectory_distances.append(np.nan if metric is None else metric)
                fit_distances.append(np.nan if fit is None else fit["distance_m"])
                x_values.append(times[len(x_values)])
        segment_index = frames[-1]["path_entrance_sets"][set_index]["segment_index"]
        entrance_label = (f"segment {segment_index} path entrance to GNSS"
                          if segment_index is not None else f"{role} path entrance to GNSS")
        series.append((
            role, entrance_label, np.asarray(x_values, dtype=float), np.asarray(trajectory_distances, dtype=float),
            np.asarray(fit_distances, dtype=float),
        ))
    available = np.zeros(len(times), dtype=bool)
    for _, _, x_values, trajectory_distances, fit_distances in series:
        available |= np.isfinite(x_values) & (
            np.isfinite(trajectory_distances) |
            (np.isfinite(fit_distances) if show_fit_lines else False)
        )
    if show_other_segments:
        available |= np.isfinite(series[0][2]) & np.asarray([
            bool(frame.get("other_segment_entrance_distances")) for frame in frames
        ])
    if show_average_boundary_width:
        available |= np.isfinite(series[0][2]) & np.asarray([
            frame.get("average_boundary_width_m") is not None for frame in frames
        ])
    first, last = 0, len(times)
    if trim_unavailable and np.any(available):
        indices = np.flatnonzero(available)
        first, last = indices[0], indices[-1] + 1
    for (role, entrance_label, x_values, trajectory_distances, fit_distances), (marker_a, marker_b), color in zip(
        series, marker_pairs, entrance_colors
    ):
        axes.plot(x_values[first:last], trajectory_distances[first:last] * 100,
                  marker=marker_a, color=color, label=entrance_label)
        if show_fit_lines:
            axes.plot(x_values[first:last], fit_distances[first:last] * 100, marker=marker_b,
                      label=f"{role} path entrance to infinite trajectory fit")
    if show_average:
        anchor_x, anchor_distance = series[0][2:4]
        second_distance = series[1][3]
        both_available = (np.isfinite(anchor_x) & np.isfinite(anchor_distance)
                          & np.isfinite(second_distance))
        pairs = [tuple(entry["segment_index"] for entry in frame["path_entrance_sets"][:2])
                 for frame in frames]
        for pair in dict.fromkeys(pairs[index] for index in np.flatnonzero(both_available)):
            average = np.full(len(times), np.nan)
            matches = both_available & np.asarray([current == pair for current in pairs])
            average[matches] = (anchor_distance[matches] + second_distance[matches]) / 2
            axes.plot(anchor_x[first:last], average[first:last] * 100, color="white",
                      linestyle="--", marker="o",
                      label=f"Average of segments {pair[0]} and {pair[1]}")
    if show_other_segments:
        segment_colors = (
            "#ff8c00", "#c77dff", "#ff5ca8", "#ffd166", "#ed6a5a", "#8c564b",
            "#e377c2", "#17becf", "#bcbd22", "#d62728", "#9467bd", "#ffbb78",
            "#7f7f7f", "#f7b6d2", "#9edae5", "#dbdb8d",
        )
        segment_indices = sorted({
            item["segment_index"] for frame in frames
            for item in frame.get("other_segment_entrance_distances", [])
        })
        for index in segment_indices:
            values = np.full(len(times), np.nan)
            for frame_index, frame in enumerate(frames):
                match = next((item for item in frame.get("other_segment_entrance_distances", [])
                              if item["segment_index"] == index), None)
                if match is not None:
                    values[frame_index] = match["distance_m"]
            axes.plot(series[0][2][first:last], values[first:last] * 100,
                      color=segment_colors[(index - 11) % len(segment_colors)],
                      linestyle=":", marker="o",
                      label=f"p{index} path entrance to GNSS")
    if show_average_boundary_width:
        widths = np.asarray([
            np.nan if frame.get("average_boundary_width_m") is None
            else frame["average_boundary_width_m"] for frame in frames
        ], dtype=float)
        axes.plot(series[0][2][first:last], widths[first:last] * 100,
                  color="violet", linestyle="-.", marker="P",
                  label="Average boundary width")
    if not np.any(available):
        axes.text(0.5, 0.5, "No distance data available", transform=axes.transAxes,
                  ha="center", va="center")
    if not trim_unavailable and not use_front_distance:
        if times[0] == times[-1]:
            axes.set_xlim(times[0] - 0.5, times[0] + 0.01)
            axes.set_xticks([times[0]])
        else:
            axes.set_xlim(times[0], times[-1])
    if use_front_distance:
        axes.invert_xaxis()
    axes.set_xlabel(
        f"{pose_label}-to-GNSS entrance distance along trajectory (m)" if use_front_distance
        else "Frame time (s from MCAP start)" if time_base == "relative"
        else "Frame time (absolute seconds)"
    )
    axes.set_ylabel(
        "Distance (cm; blue/green signed, other series absolute)"
        if show_other_segments or show_average_boundary_width
        else "Signed distance (cm; left positive)" if use_front_distance else "Distance (cm)"
    )
    axes.set_title("Path entrance validation vs path distance" if use_front_distance
                   else "Path entrance distance over time")
    if not use_front_distance:
        axes.set_ylim(bottom=0)
    else:
        axes.axhline(0, color="gray", linewidth=0.8, alpha=0.7)
    axes.grid(True, alpha=0.3)
    axes.legend(fontsize=8)


def plot_anchor_segment_trend(axes, frames, time_base):
    """Plot anchor and second segment indices over frame time, retaining gaps."""
    times = np.asarray([frame["timestamp_seconds"] for frame in frames], dtype=float)
    if not len(times):
        raise ValueError("Cannot plot anchor segments without any frames.")
    anchors = np.asarray([
        np.nan if frame["final_sor_line"] is None
        else frame["final_sor_line"]["anchor_segment_index"]
        for frame in frames
    ], dtype=float)
    seconds = np.asarray([
        np.nan if len(frame["path_entrance_sets"]) < 2
        or frame["path_entrance_sets"][1]["segment_index"] is None
        else frame["path_entrance_sets"][1]["segment_index"]
        for frame in frames
    ], dtype=float)
    axes.plot(times, anchors, color="magenta", marker="o", label="Anchor segment")
    axes.plot(times, seconds, color="lightgreen", marker="s", linestyle="--",
              label="Second-segment path entrances")
    if not np.any(np.isfinite(anchors)):
        axes.text(0.5, 0.5, "No anchor data available", transform=axes.transAxes,
                  ha="center", va="center")
    if times[0] == times[-1]:
        axes.set_xlim(times[0] - 0.5, times[0] + 0.01)
        axes.set_xticks([times[0]])
    else:
        axes.set_xlim(times[0], times[-1])
    axes.set_xlabel(
        "Frame time (s from MCAP start)" if time_base == "relative"
        else "Frame time (absolute seconds)"
    )
    axes.set_ylabel("Segment index")
    axes.set_title("Anchor and second segment over time")
    axes.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes.grid(True, alpha=0.3)
    axes.legend(fontsize=8)


def save_entrance_distance_trend(output_path, frames, pose_label, time_base):
    """Save a standalone distance trend, trimming empty leading and trailing frames."""
    figure, axes = plt.subplots(figsize=(11, 5.5), layout="constrained")
    try:
        plot_entrance_distance_trend(axes, frames, pose_label, time_base, trim_unavailable=True)
        figure.savefig(output_path, dpi=180)
    finally:
        plt.close(figure)




def estimate_start_to_midpoint_transform(start_line_fit, midpoint_points):
    """Estimate the XY rigid transform matching line endpoints to distinct nearest midpoints.

    Heading error is the signed counterclockwise start-to-midpoint rotation.
    X/Y errors are the transform's world-frame translation in metres, applied
    after rotation about the world origin: midpoint = rotation @ start + error.
    Match the two fitted endpoints to different midpoint locations using a
    minimum-total-distance assignment, then solve a proper rotation (not a
    reflection) and translation. Return a homogeneous 3x3 matrix, heading
    errors, translation components, matched points and residual RMSE.
    Return None if a line or two distinct matched positions are unavailable.
    """
    if start_line_fit is None or len(midpoint_points) < 2:
        return None
    start_points = np.asarray(start_line_fit["line_xy"], dtype=float)
    midpoint_xy = np.asarray(midpoint_points, dtype=float)[:, :2]
    distances = np.linalg.norm(start_points[:, None, :] - midpoint_xy[None, :, :], axis=2)
    # One-to-one assignment prevents both endpoints from selecting the same midpoint.
    start_indices, midpoint_indices = linear_sum_assignment(distances)
    matched_starts = start_points[start_indices]
    matched_midpoints = midpoint_xy[midpoint_indices]
    if np.linalg.norm(np.diff(matched_starts, axis=0)) == 0 or np.linalg.norm(
        np.diff(matched_midpoints, axis=0)
    ) == 0:
        return None

    start_center = matched_starts.mean(axis=0)
    midpoint_center = matched_midpoints.mean(axis=0)
    covariance = (matched_starts - start_center).T @ (matched_midpoints - midpoint_center)
    left, _, right_transpose = np.linalg.svd(covariance)
    correction = np.eye(2)
    # The determinant correction prevents the SVD solution from reflecting the rows.
    correction[-1, -1] = np.linalg.det(left @ right_transpose)
    rotation = (left @ correction @ right_transpose).T
    translation = midpoint_center - rotation @ start_center
    predicted_midpoints = (rotation @ matched_starts.T).T + translation
    residuals = np.linalg.norm(predicted_midpoints - matched_midpoints, axis=1)
    transform = np.eye(3)
    transform[:2, :2] = rotation
    transform[:2, 2] = translation
    heading_error_rad = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return {
        "matrix": transform,
        "heading_error_rad": heading_error_rad,
        "heading_error_deg": float(np.degrees(heading_error_rad)),
        "x_error_m": float(translation[0]),
        "y_error_m": float(translation[1]),
        "start_points": matched_starts,
        "midpoint_points": matched_midpoints,
        "rmse": float(np.sqrt(np.mean(residuals**2))),
    }


# Fit XY lines with RANSAC and at most 5 percent rejected points
def inlier_boundary_lines_xy(segment, individual_fit, common_fit):
    """Enclose all original first-fit inliers with common-heading-parallel lines."""
    if individual_fit is None or common_fit is None:
        return None
    points = segment[individual_fit["inlier_mask"], :2]
    if not len(points):
        return None
    direction = np.asarray(common_fit["direction"], dtype=float)
    norm = np.linalg.norm(direction)
    if direction.shape != (2,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Common heading must be a finite, nonzero XY direction.")
    if not np.isfinite(points).all():
        raise ValueError("First-fit inliers must have finite XY coordinates.")
    direction = direction / norm
    normal = np.array([-direction[1], direction[0]])
    center = points.mean(axis=0)
    relative = points - center
    along = relative @ direction
    across = relative @ normal
    endpoints = np.array([along.min(), along.max()])
    return np.array([
        center + endpoints[:, None] * direction + offset * normal
        for offset in (across.min(), across.max())
    ])


def boundary_start_midpoint_xy(boundary_lines, reference_point):
    """Choose the boundary endpoint midpoint nearest the reference in XY."""
    reference = np.asarray(reference_point, dtype=float)
    if reference.ndim != 1 or len(reference) < 2 or not np.isfinite(reference[:2]).all():
        raise ValueError("Boundary midpoint reference must contain finite XY coordinates.")
    midpoints = boundary_lines.mean(axis=0)
    return midpoints[np.argmin(np.linalg.norm(midpoints - reference[:2], axis=1))]


def project_point_onto_line_xy(point, line):
    """Project a point onto an infinite XY line."""
    point = np.asarray(point, dtype=float)
    line = np.asarray(line, dtype=float)
    if point.shape != (2,) or line.shape != (2, 2) or not np.isfinite(point).all() or not np.isfinite(line).all():
        raise ValueError("Projection requires a finite XY point and two finite XY line endpoints.")
    direction = line[1] - line[0]
    length_squared = direction @ direction
    if length_squared <= 0:
        raise ValueError("Projection requires a nondegenerate line.")
    return line[0] + ((point - line[0]) @ direction / length_squared) * direction


def dense_region_sample_indices(segment, voxel_size=0.05, max_points_per_voxel=5):
    """Keep sparse XY cells intact and spatially sample dense cells deterministically.

    Return original point indices. Cell size is in metres; Z is not voxelized.
    Preserve every point in sparse cells. In dense cells, sort by coordinates
    and retain evenly spaced ranks up to the cap, avoiding random resampling.
    Return indices in original input order so callers can sample only fitting
    data while retaining the complete cloud for density checks and plotting.
    """
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Fitting voxel size must be finite and positive.")
    if not isinstance(max_points_per_voxel, (int, np.integer)) or max_points_per_voxel < 1:
        raise ValueError("Maximum fitting points per voxel must be a positive integer.")
    if not len(segment):
        return np.empty(0, dtype=int)
    if not np.isfinite(segment).all():
        raise ValueError("Fitting points must be finite.")
    cells = np.floor(segment[:, :2] / voxel_size)
    _, groups, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    order = np.lexsort((segment[:, 2], segment[:, 1], segment[:, 0], groups))
    group_counts = counts[groups[order]]
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    ranks = np.arange(len(segment)) - starts
    retained_counts = np.minimum(group_counts, max_points_per_voxel)
    # Integer bucket transitions select evenly distributed ranks within each cell.
    keep = ((ranks + 1) * retained_counts // group_counts
            > ranks * retained_counts // group_counts)
    return np.sort(order[keep])


# RANSAC implementation retained alongside the alternative trimmed-PCA fitter.
def fit_segment_ransac(
    segment, max_trials=10, seed=42, common_heading=None, retained_percentile=0.95,
    sample_indices=None,
):
    """Fit a robust XY row line, optionally using a sampled subset of XYZ points.

    retained_percentile is a fraction, e.g. 0.95; retain the lowest-residual
    points after RANSAC. Without common_heading, refit their orthogonal line.
    With a heading, fix the direction and use their median perpendicular offset.
    sample_indices restrict fitting only; returned masks and residuals always
    align with the original segment. Fall back to the full cloud if the sample
    is degenerate, and return None when no two distinct fitting points exist.

    Return origin, unit direction, finite XY endpoints, inlier mask, residuals,
    inlier RMSE and the number of points used for fitting. Z is not fitted.
    """
    full_points = segment[:, :2]
    points = full_points if sample_indices is None else full_points[sample_indices]
    if sample_indices is not None and len(np.unique(points, axis=0)) < 2:
        points = full_points
        sample_indices = None
    if len(points) < 2 or len(np.unique(points, axis=0)) < 2:
        return None
    rejected_count = int(len(points) * (1 - retained_percentile))
    retained_count = len(points) - rejected_count
    initial_model = ski.measure.LineModelND.from_estimate(points)
    initial_residuals = initial_model.residuals(points)
    # Adapt the RANSAC distance threshold to the requested retained fraction.
    threshold = max(float(np.partition(initial_residuals, retained_count - 1)[retained_count - 1]), 1e-9)
    model, _ = ski.measure.ransac(
        points,
        ski.measure.LineModelND,
        min_samples=min(100, len(points)),
        residual_threshold=threshold,
        is_data_valid=lambda sample: np.any(np.ptp(sample, axis=0) > 0),
        max_trials=max_trials,
        stop_probability=0.99,
        rng=seed,
    )
    if model is None:
        raise ValueError("RANSAC could not find a valid line for a nondegenerate segment.")
    retained_indices = np.argsort(model.residuals(points), kind="stable")[:retained_count]
    inlier_mask = np.zeros(len(points), dtype=bool)
    inlier_mask[retained_indices] = True
    if common_heading is None:
        model = ski.measure.LineModelND.from_estimate(points[inlier_mask])
        origin, direction = model.origin, model.direction
    else:
        direction = np.asarray(common_heading, dtype=float)
        heading_norm = np.linalg.norm(direction)
        if not np.isfinite(heading_norm) or heading_norm == 0:
            raise ValueError("Common RANSAC heading must be finite and nonzero.")
        direction = direction / heading_norm
        normal = np.array([-direction[1], direction[0]])
        origin = normal * np.median(points[inlier_mask] @ normal)
    # Classify original points so masks, heading weights and plotted rejects
    # retain their original-cloud meaning after fitting on sampled points.
    full_residuals = (
        model.residuals(full_points) if common_heading is None
        else np.abs((full_points - origin) @ normal)
    )
    full_retained_count = len(full_points) - int(len(full_points) * (1 - retained_percentile))
    if sample_indices is not None:
        retained_indices = np.argsort(full_residuals, kind="stable")[:full_retained_count]
        inlier_mask = np.zeros(len(full_points), dtype=bool)
        inlier_mask[retained_indices] = True
    along_line = (full_points[inlier_mask] - origin) @ direction
    line_xy = origin + np.array([along_line.min(), along_line.max()])[:, None] * direction
    if common_heading is None:
        residuals = full_residuals
    else:
        residuals = full_residuals
    return {
        "origin": origin,
        "direction": direction,
        "inlier_mask": inlier_mask,
        "line_xy": line_xy,
        "residuals": residuals,
        "inlier_rmse": float(np.sqrt(np.mean(residuals[inlier_mask] ** 2))),
        "fit_point_count": len(points),
    }




def process_world_cloud(xyz_world, gnss_position, recorded_end_of_row_xyz, orientations, gnss_heading):
    """Run row/start detection, printing and returning processing time in milliseconds.

    Inputs are world-frame XYZ arrays, aligned end-of-row XYZW quaternions,
    a GNSS translation with x/y fields, and a heading in radians. Detection
    settings are read from the module's parameter cell.

    Extend row ends, segment the cloud, fit individual and common-heading
    lines, detect/filter starts, and estimate a start-to-midpoint XY transform.
    Fit the recorded EOR line. The frame workflow selects the anchor start and
    builds its EOR-angle SOR line.
    Return a dictionary containing intermediate geometry, fits, starts,
    rejected points and timing for inspection and plotting. The plot-only
    height cutoff is not applied here. Timing excludes bag loading and plotting.
    """
    computation_start = perf_counter()
    # Build a shared row coordinate system before fitting individual segments.
    end_of_row_xyz, orientations = extend_end_of_row_points(
        xyz_world, recorded_end_of_row_xyz, orientations, max_end_of_row_extension_distance
    )
    midpoints = midpoints_between_points(end_of_row_xyz)
    segments, ids, boundaries, origin, direction = segment_cloud_by_end_of_row_x(
        xyz_world, end_of_row_xyz, orientations
    )
    segments, ids, fov_excluded_segments = exclude_segments_near_lidar_fov(
        segments, ids, gnss_position, gnss_heading, distance=segment_fov_distance,
        fov_angle_deg=lidar_fov_angle_deg,
    )

    # Sampling reduces fitting cost; inlier masks still cover the original points.
    fitting_samples = [
        dense_region_sample_indices(segment, fitting_voxel_size, fitting_max_points_per_voxel)
        if downsample_fitting else None for segment in segments  #
    ]
    individual_fits = [
        fit_segment_ransac(
            segment,
            max_trials=max_RANSAC_trials,
            retained_percentile=retained_percentile,
            sample_indices=sample,
        )
        for segment, sample in zip(segments, fitting_samples)
    ]
    valid_fits = [fit for fit in individual_fits if fit is not None][:-1]
    if valid_fits:
        reference = direction if len(end_of_row_xyz) else valid_fits[0]["direction"]
        # A line has two equivalent directions; align signs before averaging headings.
        aligned = [
            fit["direction"] if np.dot(fit["direction"], reference) >= 0
            else -fit["direction"] for fit in valid_fits
        ]
        heading = np.average(
            aligned, axis=0, weights=[fit["inlier_mask"].sum() for fit in valid_fits]
        )
        heading_norm = np.linalg.norm(heading)
        heading = heading / heading_norm if heading_norm > 1e-8 else reference
    else:
        heading = direction if len(end_of_row_xyz) else None
    common_fits = [
        fit_segment_ransac(
            segment,
            max_trials=max_RANSAC_trials,
            retained_percentile=retained_percentile,
            common_heading=heading,
            sample_indices=sample,
        )
        for segment, sample in zip(segments, fitting_samples)
    ]
    fit_count = len(segments) - int(bool(len(end_of_row_xyz)))
    if heading is None:
        first_fit = next((fit for fit in common_fits[:fit_count] if fit is not None), None)
        if first_fit is not None:
            heading = first_fit["direction"]
    starts = []
    if heading is not None and fit_count > 0:
        inlier_segments = []
        for segment, fit in zip(segments[:fit_count], individual_fits[:fit_count]):
            if fit is None:
                if len(segment):
                    log_print("No individual RANSAC fit for a segment; its start is unavailable.")
                inlier_segments.append(segment[:0])
            else:
                inlier_segments.append(segment[fit["inlier_mask"]])
        starts = find_segment_starts_nearest_to_gnss(
            inlier_segments, heading, [gnss_position.x, gnss_position.y],
            start_point_min_neighbors, start_point_neighbor_radius,
        )
        starts = project_segment_starts_onto_fit_lines(starts, common_fits)
        if len(end_of_row_xyz):
            starts = filter_starts_near_end_of_row(
                starts, end_of_row_xyz, start_point_max_end_of_row_distance
            )
        else:
            log_print("No end-of-row points available; skipping start-to-EOR distance filter.")
        starts = filter_starts_away_from_lidar_fov(
            starts, gnss_position, gnss_heading, margin_fov_distance, lidar_fov_angle_deg
        )
    eor_line = fit_end_of_row_line(recorded_end_of_row_xyz, direction)
    if eor_line is None:
        log_print("Cannot determine EOR line direction; EOR-angle SOR line unavailable.")
    # The frame workflow selects the anchor start and builds the SOR line.
    start_line = None
    final_start_line = None
    transform = None
    rejected = [
        segment[~fit["inlier_mask"]] for segment, fit in zip(segments, individual_fits)
        if fit is not None
    ]
    result = {
        "xyz_world": xyz_world, "gnss_position": gnss_position, "gnss_heading": gnss_heading,
        "recorded_end_of_row_xyz": recorded_end_of_row_xyz, "end_of_row_xyz": end_of_row_xyz,
        "midpoints": midpoints, "segments": segments, "segment_ids": ids,
        "boundaries": boundaries, "origin": origin, "direction": direction,
        "individual_fits": individual_fits, "common_fits": common_fits,
        "fit_count": fit_count, "segment_starts": starts, "start_line_fit": start_line,
        "end_of_row_line_fit": eor_line, "final_start_line_fit": final_start_line,
        "start_midpoint_transform": transform,
        "fov_excluded_segment_indices": fov_excluded_segments,
        "ransac_outliers": np.vstack(rejected) if rejected else np.empty((0, 3)),
    }
    result["computation_time_ms"] = (perf_counter() - computation_start) * 1000.0
    log_print(f"process_world_cloud computation time: {result['computation_time_ms']:.3f} ms")
    return result


# %%#######################################################################################
################################### PARAMETERS ############################################
###########################################################################################

# Select an MCAP file and its recording metadata.

## test
## Modena 2026-11-03_11-44-17
mcap_file_path = "/home/burak.erdogan/Desktop/Projects/Pernav/data/fixed_data/rosbag2_2026_10_28-14_30_56_0.mcap"
metadata_path = "/home/burak.erdogan/Desktop/Projects/Pernav/data/fixed_data/metadata.yaml"
timestamp_start_seconds = 55
timestamp_end_seconds = 70


bag_topic = "/pcl_prep"
lidar_pose_topic = "/pose_lidar2rearAxle"
gnss_topic = "/pose_rearAxle2worldGNSS"
#gnss_topic = "/pose_rearAxle2worldKF"
#gnss_topic_only_line = "/pose_rearAxle2worldKF"
gnss_topic_only_line = ""
end_of_row_topic = "/end_of_row"
image_topic = "/image_rgb"  # Set to "" to omit the camera image.
image_max_offset_seconds = "0.5"
NANOSECONDS = 1_000_000_000
enable_chassis_exclusion = True
chassis_exclusion_x_min = -0.3
chassis_exclusion_x_max = 3.8
chassis_exclusion_y_min = -0.9
chassis_exclusion_y_max = 0.9

timestamp_step_seconds = 0.5
gnss_validation_before_seconds = "2.0"
gnss_validation_after_seconds = "30.0"
window_duration_seconds = "0.5"  # [s]
time_base = "relative"

start_point_min_neighbors = 5  # adapt when changing the window size
start_point_neighbor_radius = 0.25  # neighborhood radius for start detection [m]
margin_end_of_row = 2.0  # maximum distance from EOR to a start [m]
max_end_of_row_extension_distance = 12.0  # maximum EOR extrapolation [m]
segment_fov_distance = 0.5  # exclude segments near an FOV boundary [m]
margin_fov_distance = 0.5  # minimum start distance from an FOV boundary [m]
lidar_fov_angle_deg = 120.0  # total horizontal field of view
retained_percentile = 0.99  # fraction retained after RANSAC fitting
downsample_fitting = True
fitting_voxel_size = 0.1  # XY cell width for line fitting [m]
fitting_max_points_per_voxel = 3
max_RANSAC_trials = 2
start_point_max_end_of_row_distance = margin_end_of_row
sor_plot_extension_distance = 7.0  # plotting-only endpoint extension [m]
entrance_line_length = 4.0  # entrance lines for plotting and validation [m]
selected_trajectory_length = 10.0  # distance along the validation trajectory [m]

show_plot = "ipykernel" in sys.modules  # Set True to display interactive notebook figures.
validation_before_ns = timestamp_nanoseconds(gnss_validation_before_seconds)
validation_after_ns = timestamp_nanoseconds(gnss_validation_after_seconds)
image_max_offset_ns = timestamp_nanoseconds(image_max_offset_seconds)
if validation_before_ns < 0 or validation_after_ns < 0:
    raise ValueError("Validation window durations must be nonnegative.")
if image_max_offset_ns < 0:
    raise ValueError("Camera image maximum time offset must be nonnegative.")
validate_bag_input(mcap_file_path, metadata_path)
bag_name = Path(mcap_file_path).name
results_folder = Path("results") / (
    f"{bag_name}_{timestamp_start_seconds:g}s_to_{timestamp_end_seconds:g}s_"
    f"final_fixed_{gnss_topic.rsplit('/', 1)[-1]}_alignment_vine_width_bias"
)
results_folder.mkdir(parents=True, exist_ok=True)
png_folder = results_folder / "png"
png_folder.mkdir(exist_ok=True)
neighborhood_folder = results_folder / "segment_start_neighborhoods"
neighborhood_folder.mkdir(exist_ok=True)
inspection_folder = results_folder / "entrance_inspection"
inspection_folder.mkdir(exist_ok=True)
log_file = (results_folder / "run.log").open("w", encoding="utf-8")
atexit.register(log_file.close)
run_summary = {
    "settings": {
        "mcap_file_path": mcap_file_path,
        "metadata_path": metadata_path,
        "topics": {"point_cloud": bag_topic, "gnss": gnss_topic,
                   "visualization_only": gnss_topic_only_line, "end_of_row": end_of_row_topic,
                   "camera_image": image_topic},
        "timestamp_start_seconds": timestamp_start_seconds,
        "timestamp_end_seconds": timestamp_end_seconds,
        "timestamp_step_seconds": timestamp_step_seconds,
        "time_base": time_base,
        "cloud_window_seconds": float(window_duration_seconds),
        "camera_image_max_offset_seconds": float(image_max_offset_seconds),
        "gnss_validation_before_seconds": float(gnss_validation_before_seconds),
        "gnss_validation_after_seconds": float(gnss_validation_after_seconds),
        "chassis_exclusion": {
            "enabled": enable_chassis_exclusion,
            "application": "accumulated_world_xy",
            "x_min_m": chassis_exclusion_x_min, "x_max_m": chassis_exclusion_x_max,
            "y_min_m": chassis_exclusion_y_min, "y_max_m": chassis_exclusion_y_max,
        },
        "start_point_min_neighbors": start_point_min_neighbors,
        "start_point_neighbor_radius_m": start_point_neighbor_radius,
        "start_point_source": "individual_ransac_inliers",
        "start_line_selection": "closest_start_each_side_of_trajectory_tracked_anchor",
        "start_point_max_end_of_row_distance_m": start_point_max_end_of_row_distance,
        "max_end_of_row_extension_distance_m": max_end_of_row_extension_distance,
        "segment_fov_distance_m": segment_fov_distance,
        "start_fov_margin_m": margin_fov_distance,
        "lidar_fov_angle_deg": lidar_fov_angle_deg,
        "line_fit_method": "RANSAC",
        "ransac_retained_percentile": retained_percentile,
        "ransac_max_trials": max_RANSAC_trials,
        "downsample_fitting": downsample_fitting,
        "fitting_voxel_size_m": fitting_voxel_size,
        "fitting_max_points_per_voxel": fitting_max_points_per_voxel,
        "max_distance_after_end_of_row_m": MAX_DISTANCE_AFTER_END_OF_ROW,
        "sor_plot_extension_distance_m": sor_plot_extension_distance,
        "entrance_line_length_m": entrance_line_length,
    },
    "frames": [],
}
summary_path = results_folder / "summary.json"
entrance_table_path = results_folder / "entrance_position_table.csv"
write_run_summary(summary_path, run_summary)
save_entrance_position_table(entrance_table_path, run_summary["frames"])
anchor_track = {"line": None}
for frame_index, (timestamp_seconds, _, _) in enumerate(separation_schedule(
    timestamp_start_seconds,
    timestamp_end_seconds,
    timestamp_step_seconds,
    timestamp_step_seconds,
)):
    if frame_index:
        log_print("-" * 80)
    save_path = str(png_folder / (timestamp_seconds.replace(".", "_") + ".png"))
    log_print(f"Processing timestamp: {timestamp_seconds}")

    ##########################################################################################
    ################################### START OF ALGORITHM #####################################
    ############################################################################################
    """Run the configured single-timestamp workflow."""
    window_ns = timestamp_nanoseconds(window_duration_seconds)
    clouds, frame, times, bag_start_ns, bag_end_ns, lower, upper = load_cloud_window(
        mcap_file_path, timestamp_nanoseconds(timestamp_seconds), window_ns, time_base
    )
    camera_image, camera_time = None, None
    if image_topic:
        camera_image, camera_time = load_nearest_camera_image(
            mcap_file_path, image_topic, upper, image_max_offset_ns
        )
        if camera_time is not None:
            log_print(
                f"Camera image: {(camera_time - bag_start_ns) / NANOSECONDS:.3f} s "
                f"(offset {(camera_time - upper) / NANOSECONDS:+.3f} s)."
            )
    # Include earlier poses so the first cloud in the selected window can use
    # the latest pose strictly before its recording timestamp.
    poses, pose_times = load_gnss_window(mcap_file_path, bag_start_ns, upper, gnss_topic)
    gnss_path_start_ns, gnss_path_end_ns = validation_window_bounds(
        upper, bag_start_ns, bag_end_ns, validation_before_ns, validation_after_ns
    )
    gnss_path_poses, gnss_path_times = load_gnss_window(
        mcap_file_path,
        gnss_path_start_ns,
        gnss_path_end_ns,
        gnss_topic,
    )
    gnss_path = np.asarray([
        [pose.transform.translation.x, pose.transform.translation.y]
        for pose in gnss_path_poses
    ])
    if gnss_topic_only_line:
        line_poses, _ = load_gnss_window(
            mcap_file_path, gnss_path_start_ns, gnss_path_end_ns, gnss_topic_only_line
        )
        line_path = np.asarray([
            [pose.transform.translation.x, pose.transform.translation.y]
            for pose in line_poses
        ])
    xyz, selected_times = cloud_window_in_world(clouds, times, frame, poses, pose_times)
    gnss_pose_index = int(np.argmin(np.abs(pose_times - upper)))
    gnss_pose = poses[gnss_pose_index]
    gnss_pose_time = pose_times[gnss_pose_index]
    if enable_chassis_exclusion:
        chassis = chassis_exclusion_outline(
            gnss_pose, chassis_exclusion_x_min, chassis_exclusion_x_max,
            chassis_exclusion_y_min, chassis_exclusion_y_max,
        )
        count_before = len(xyz)
        xyz = exclude_chassis_points(xyz, chassis)
        log_print(f"Accumulated chassis exclusion removed {count_before - len(xyz)} points.")
    pose_label = gnss_pose.child_frame_id
    gnss = gnss_pose.transform.translation
    ends, eor_time, orientations = load_latest_valid_end_of_row(mcap_file_path, upper)
    if eor_time is None:
        log_print(f"Warning: no valid {end_of_row_topic} message at or before this frame.")
    else:
        log_print(f"EOR message age: {(upper - eor_time) / NANOSECONDS:.3f} s")
    forward_points = cloud_in_world(
        np.array([[0., 0., 0.], [1., 0., 0.]]), "rearAxle", gnss_pose
    )
    forward = forward_points[1, :2] - forward_points[0, :2]
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("GNSS forward axis cannot be projected onto the XY plot.")
    gnss_heading = float(np.arctan2(forward[1], forward[0]))
    result = process_world_cloud(xyz, gnss, ends, orientations, gnss_heading)
    base_result = result
    row_entry = trajectory_row_entry(
        gnss_path, base_result["end_of_row_line_fit"], base_result["direction"]
    )
    start_offsets = start_side_offsets(base_result["segment_starts"], row_entry)
    if row_entry is None:
        log_print("Trajectory row entry unavailable: no fitted EOR line or usable trajectory.")
    else:
        log_print(
            f"Trajectory row entry: {row_entry['point_xy']}, travel direction "
            f"{row_entry['direction_xy']}, crossed EOR line: {row_entry['crossed']}"
        )
    for index, offset in sorted(start_offsets.items()):
        log_print(f"Segment {index} start lateral offset from trajectory: {offset:+.3f} m (left positive)")
    spacing_result = recorded_eor_spacing(base_result["recorded_end_of_row_xyz"], base_result["direction"])
    adjacency_limit = None if spacing_result is None else spacing_result[0]
    adjacent_offsets = adjacent_start_offsets(start_offsets, adjacency_limit)
    anchor_index, anchor_reason = select_anchor_segment(
        anchor_track["line"], base_result["segment_starts"], adjacent_offsets,
        0.5 * spacing_result[0] if spacing_result is not None else 1.0,
    )
    sor_line, anchor_entrances, second_index, second_entrances = None, None, None, None
    if anchor_index is None:
        anchor_track["line"] = None
        log_print("Anchor segment unavailable: no detectable segment start within the adjacency "
                  "limit of the trajectory on either side.")
    else:
        anchor_fit = base_result["common_fits"][anchor_index]
        anchor_track["line"] = (anchor_fit["origin"], anchor_fit["direction"])
        anchor_start = next(entry for entry in base_result["segment_starts"] if entry[0] == anchor_index)
        sor_line = eor_angle_sor_line(
            anchor_start, anchor_fit, base_result["end_of_row_line_fit"], base_result["direction"]
        )
        anchor_entrances = generate_sov_entrances(
            sor_line, base_result["recorded_end_of_row_xyz"], base_result["direction"],
            sor_plot_extension_distance,
        )
        anchor_side = start_offsets.get(anchor_index)
        if anchor_side is not None:
            left_index, right_index = closest_starts_each_side(adjacent_offsets)
            second_index = right_index if anchor_side > 0 else left_index
            if second_index is not None:
                second_entrances = generate_second_segment_entrances(
                    anchor_entrances, sor_line, base_result["common_fits"][second_index],
                    second_index, sor_plot_extension_distance,
                )
        log_print(f"Anchor segment {anchor_index} ({anchor_reason}); "
                  f"second segment {second_index} on the other side of the trajectory")
    starts_by_index = {
        index: point for index, point, _, density_passed in base_result["segment_starts"]
        if density_passed
    }
    segment_fit_entrances = generate_segment_fit_entrances(
        anchor_entrances, sor_line, base_result["common_fits"], base_result["fit_count"],
        sor_plot_extension_distance, starts_by_index,
    )
    result = {**base_result, "final_start_line_fit": sor_line}
    front_point = cloud_in_world(
        np.array([[chassis_exclusion_x_max,
                   (chassis_exclusion_y_min + chassis_exclusion_y_max) / 2, 0.0]]),
        "rearAxle", gnss_pose,
    )[0]
    log_print(f"Tractor front point in world XYZ: {front_point}")
    current_path_index = int(np.argmin(np.abs(gnss_path_times - gnss_pose_time)))
    anchor_set = evaluate_entrance_set(
        "anchor", anchor_entrances, result, gnss_path, gnss_path_times, bag_start_ns,
        current_path_index, pose_label,
    )
    second_set = evaluate_entrance_set(
        "second", second_entrances, result, gnss_path, gnss_path_times, bag_start_ns,
        current_path_index, pose_label, shared=anchor_set,
    )
    entrance_sets = [anchor_set, second_set]
    primary_set = entrance_sets[0]
    entrances = primary_set["entrances"]
    entrance_validation = primary_set["validation"]
    other_segment_distances = closest_fit_entrances_to_gnss(
        segment_fit_entrances, primary_set["gnss_entrance"],
        (anchor_index, second_index),
    )
    log_print(f"Point clouds: {len(clouds)}; segments: {len(result['segments'])}; "
        f"starts: {len(result['segment_starts'])}")
    max_gnss_offset_s = float(np.max(np.asarray(times) - selected_times) / NANOSECONDS)
    log_print(f"Maximum cloud-to-{pose_label} offset: {max_gnss_offset_s:.3f} s")
    for index, point, neighbors, density in result["segment_starts"]:
        log_print(f"Segment {index} start: {point}; neighbors: {neighbors}; density passed: {density}")
    final_start_line = result["final_start_line_fit"]
    if result["end_of_row_line_fit"] is not None:
        log_print(f"EOR line angle from local X: {np.degrees(result['end_of_row_line_fit']['angle_rad']):+.3f} deg")
    if final_start_line is not None:
        log_print(
            f"EOR-angle SOR through segment {final_start_line['anchor_segment_index']} start; "
            f"direction {final_start_line['direction']}"
        )
    frame_summary = make_frame_summary(
        result, timestamp_seconds, len(clouds), max_gnss_offset_s,
        {"entrance_line_alignment": entrance_validation,
         "entrance_to_trajectory_fit": primary_set["fit_distance"]},
    )
    frame_summary["tractor_front_point_world_xyz"] = front_point
    frame_summary["gnss_entrance_sor_intersection"] = primary_set["gnss_entrance_match"]
    frame_summary["rear_axle_to_gnss_entrance_path_distance_m"] = primary_set["rear_axle_distance"]
    frame_summary["sov_spaced_entrances"] = entrances
    frame_summary["segment_fit_intersection_entrances"] = [
        {"segment_index": index, "intersection_xy": entry["anchor_xy"],
         "spacing_m": entry["spacing_m"], "offsets_m": entry["offsets_m"],
         "points_xy": entry["points_xy"]}
        for index, entry in sorted(segment_fit_entrances.items())
    ]
    frame_summary["other_segment_entrance_distances"] = other_segment_distances
    frame_summary["path_entrance_sets"] = [
        {"role": entry["role"], "segment_index": entry["segment_index"],
         "entrances": entry["entrances"],
         "validation": {"entrance_line_alignment": entry["validation"],
                        "entrance_to_trajectory_fit": entry["fit_distance"]},
         "signed_distances_m": list(entry["signed_distances"]),
         "rear_axle_path_distance_m": entry["rear_axle_distance"]}
        for entry in entrance_sets
    ]
    heading_angle = trajectory_common_heading_angle(
        primary_set["trajectory_fit"], result["common_fits"], result["fit_count"]
    )
    frame_summary["trajectory_to_common_heading_angle_deg"] = (
        None if heading_angle is None else heading_angle["angle_deg"]
    )
    frame_summary["trajectory_to_common_heading_reference_segment"] = (
        None if heading_angle is None else heading_angle["segment_index"]
    )
    frame_summary["anchor_selection"] = {
        "anchor_segment_index": anchor_index, "reason": anchor_reason,
        "second_segment_index": second_index, "row_entry": row_entry,
        "adjacency_limit_m": adjacency_limit,
        "adjacent_segment_indices": sorted(adjacent_offsets),
        "start_lateral_offsets_m": start_offsets,
    }
    frame_summary["camera_image"] = (
        {"record_time_from_bag_start_seconds": (camera_time - bag_start_ns) / NANOSECONDS,
         "offset_from_frame_seconds": (camera_time - upper) / NANOSECONDS}
        if camera_time is not None else None
    )
    boundary_lines_by_index = {}
    boundary_widths = {}
    for index in sorted(starts_by_index):
        if index >= result["fit_count"]:
            continue
        lines = inlier_boundary_lines_xy(
            result["segments"][index], result["individual_fits"][index],
            result["common_fits"][index],
        )
        if lines is not None:
            boundary_lines_by_index[index] = lines
            boundary_widths[index] = float(np.linalg.norm(lines[1, 0] - lines[0, 0]))
    frame_summary["average_boundary_width_m"] = (
        float(np.mean(list(boundary_widths.values()))) if boundary_widths else None
    )
    ##########################################################################################
    ################################### START OF PLOTTING #####################################
    ############################################################################################

    if show_plot:
        with plt.ioff():
            figure = plt.figure(figsize=(24, 20))
    else:
        figure = plt.figure(figsize=(24, 20))
    figure.set_layout_engine(None)
    grid = figure.add_gridspec(
        2, 2, left=0.055, right=0.97,
        bottom=0.07, top=0.93,
        width_ratios=(1, 1), height_ratios=(3, 1), wspace=0.16, hspace=0.32,
    )
    top_grid = grid[0, :].subgridspec(
        1, 3, width_ratios=(1.1, 0.85, 1.3), wspace=0.06,
    )
    axes = figure.add_subplot(top_grid[0, 0])
    axes.set_anchor("E")
    legend_axes = figure.add_subplot(top_grid[0, 1])
    legend_axes.set_axis_off()
    trend_axes = figure.add_subplot(grid[1, 0])
    anchor_axes = figure.add_subplot(grid[1, 1])
    frame_history = [*run_summary["frames"], frame_summary]
    plot_entrance_distance_trend(
        trend_axes, frame_history, pose_label, time_base, use_front_distance=True,
        show_fit_lines=False, show_average=True, show_other_segments=True,
        show_average_boundary_width=True,
    )
    plot_anchor_segment_trend(anchor_axes, frame_history, time_base)
    trend_axes.set_title(f"Plot 4: {trend_axes.get_title()}")
    anchor_axes.set_title(f"Plot 5: {anchor_axes.get_title()}")
    if image_topic:
        right_grid = top_grid[0, 2].subgridspec(
            2, 1, height_ratios=(1.8, 1), hspace=0.18,
        )
        camera_axes = figure.add_subplot(right_grid[0])
        trajectory_axes = figure.add_subplot(right_grid[1])
        camera_axes.set_anchor("NW")
        if camera_image is None:
            camera_axes.text(0.5, 0.5, f"{image_topic} image unavailable",
                             ha="center", va="center", transform=camera_axes.transAxes)
            camera_axes.set_title(f"Plot 2: {image_topic} image unavailable")
        else:
            camera_axes.imshow(camera_image)
            camera_axes.set_title(
                f"Plot 2: {image_topic} | {(camera_time - bag_start_ns) / NANOSECONDS:.3f} s "
                f"(offset {(camera_time - upper) / NANOSECONDS:+.3f} s)"
            )
        camera_axes.set_axis_off()
    else:
        trajectory_axes = figure.add_subplot(top_grid[0, 2])
    trajectory_axes.set_title("Plot 3: Path entrances - into-row trajectories and fits (XY; axis scales differ)")
    trajectory_axes.set_xlabel("World X [m]")
    trajectory_axes.set_ylabel("World Y [m]")
    trajectory_axes.grid(True, alpha=0.25)
    common_set = entrance_sets[0]
    if common_set["displayed_fit"] is not None and entrances is not None:
        plot_trajectory_corridors(
            trajectory_axes, result["xyz_world"], [common_set["displayed_fit"]],
            entrances["spacing_m"],
        )
    else:
        trajectory_axes.text(
            0.5, 0.95, "Point-cloud corridor unavailable (fit or EOR spacing missing)",
            transform=trajectory_axes.transAxes, ha="center", va="top",
        )
    if common_set["selected_trajectory"] is None:
        trajectory_axes.text(
            0.5, 0.5, "Selected trajectory unavailable",
            transform=trajectory_axes.transAxes, ha="center", va="center",
        )
    else:
        points = common_set["selected_trajectory"]["points_xy"]
        trajectory_axes.plot(
            points[:, 0], points[:, 1], color="springgreen", linewidth=2.5,
            label=f"Into-row trajectory ({common_set['selected_trajectory']['length_m']:.2f} m)",
        )
        if common_set["displayed_fit"] is None:
            trajectory_axes.text(
                0.5, 0.05, "Least-squares fit unavailable",
                transform=trajectory_axes.transAxes, ha="center", va="bottom",
            )
        else:
            fit_line = common_set["displayed_fit"]
            trajectory_axes.plot(
                fit_line[:, 0], fit_line[:, 1], color="dodgerblue",
                linestyle="--", linewidth=2, label="Least-squares fit",
            )
    for entrance_set in entrance_sets:
        if entrance_set["validation"] is None:
            continue
        style = ENTRANCE_SET_STYLES[entrance_set["role"]]
        entrance = entrance_set["validation"]["entrance_line_xy"][0]
        trajectory_axes.scatter(
            [entrance[0]], [entrance[1]], marker=style["marker"], s=70, color=style["entrance"],
            edgecolors="white", linewidths=0.6, zorder=5,
            label=f"Selected path entrance ({entrance_set['label']})",
        )
    if common_set["selected_trajectory"] is not None or any(
        entry["validation"] is not None for entry in entrance_sets
    ):
        trajectory_axes.legend(fontsize=8)
    layers = {}

    def add_layer(label, *artists):
        layers.setdefault(label, []).extend(artists)

    # pcl segmentation plot
    xyz = result["xyz_world"]
    ids = result["segment_ids"]
    segmented = ids >= 0
    segment_count = len(result["segments"])
    scatter = axes.scatter(
        xyz[segmented, 0], xyz[segmented, 1], c=ids[segmented], s=3,
        cmap=plt.get_cmap("tab20", segment_count), vmin=-0.5, vmax=segment_count - 0.5,
        linewidths=0, rasterized=True,
    )
    add_layer("Segmented point cloud", scatter)
    if np.any(~segmented):
        excluded = axes.scatter(
            xyz[~segmented, 0], xyz[~segmented, 1], s=1, color="dimgray",
            linewidths=0, label="Excluded by end-of-row or segment FOV limit",
        )
        add_layer("Excluded points", excluded)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("World X [m]")
    axes.set_ylabel("World Y [m]")
    axes.set_title(
        f"Plot 1: {bag_topic} + {end_of_row_topic} | {timestamp_seconds} s end, "
        f"{window_duration_seconds} s window | frame: world"
    )
    axes.grid(True, alpha=0.25)
    plot_xy = np.vstack((xyz[:, :2], [[gnss.x, gnss.y]]))
    axes.set_xlim(plot_xy[:, 0].min() - 1.0, plot_xy[:, 0].max() + 1.0)
    axes.set_ylim(plot_xy[:, 1].min() - 1.0, plot_xy[:, 1].max() + 1.0)

    if len(gnss_path):
        trajectory = plot_gnss_trajectory(axes, gnss_path)
        label = f"{pose_label} trajectory (validation)"
        trajectory.set_label(label)
        add_layer(label, trajectory)
    for entrance_set in entrance_sets:
        (entrances_s, row_lines_s, validation_s, gnss_entrance_s, rear_axle_distance_s, route_s,
         selected_trajectory_s, trajectory_fit_s, fit_distance_s, displayed_fit_s,
         signed_distances_s) = (entrance_set[key] for key in ENTRANCE_SET_KEYS)
        style = ENTRANCE_SET_STYLES[entrance_set["role"]]
        set_text = entrance_set["label"]
        if selected_trajectory_s is not None and entrance_set["role"] == "anchor":
            points = selected_trajectory_s["points_xy"]
            label = f"Into-row trajectory ({selected_trajectory_s['length_m']:.2f} m)"
            selected_path, = axes.plot(
                points[:, 0], points[:, 1], color=style["trajectory"], linewidth=3.5,
                zorder=8, label=label,
            )
            add_layer(label, selected_path)
        if displayed_fit_s is not None and entrance_set["role"] == "anchor":
            label = "Selected trajectory least-squares fit"
            fit_line, = axes.plot(
                displayed_fit_s[:, 0], displayed_fit_s[:, 1], color=style["fit"],
                linestyle="--", linewidth=2.5, zorder=9, label=label,
            )
            add_layer(label, fit_line)
        if fit_distance_s is not None:
            connector = np.vstack((fit_distance_s["entrance_point_xy"], fit_distance_s["closest_point_xy"]))
            label = f"Entrance-to-infinite-fit line: {fit_distance_s['distance_m']:.2f} m ({set_text})"
            distance_line, = axes.plot(
                connector[:, 0], connector[:, 1], color=style["connector"], linestyle=":",
                linewidth=2, marker="o", markersize=4, zorder=12, label=label,
            )
            add_layer(label, distance_line)
            xlim, ylim = axes.get_xlim(), axes.get_ylim()
            axes.set_xlim(min(xlim[0], connector[:, 0].min()), max(xlim[1], connector[:, 0].max()))
            axes.set_ylim(min(ylim[0], connector[:, 1].min()), max(ylim[1], connector[:, 1].max()))
    if gnss_topic_only_line:
        trajectory = plot_gnss_trajectory(axes, line_path)
        trajectory.set_color("mediumpurple")
        trajectory.set_linestyle("--")
        label = f"{line_poses[0].child_frame_id} trajectory (visualization only)"
        trajectory.set_label(label)
        add_layer(label, trajectory)

    # GNSS and LiDAR origin plot
    gnss = result["gnss_position"]
    label = f"{pose_label} at cloud time"
    gnss_marker = axes.scatter([gnss.x], [gnss.y], marker="*", s=500, color="white",
                               edgecolors="black", zorder=4, label=label)
    add_layer(label, gnss_marker)
    front_marker = axes.scatter(
        [front_point[0]], [front_point[1]], marker="P", s=150, color="yellow",
        edgecolors="black", zorder=13,
    )
    add_layer("Tractor front point (chassis rectangle)", front_marker)
    xlim, ylim = axes.get_xlim(), axes.get_ylim()
    axes.set_xlim(min(xlim[0], front_point[0] - 0.5), max(xlim[1], front_point[0] + 0.5))
    axes.set_ylim(min(ylim[0], front_point[1] - 0.5), max(ylim[1], front_point[1] + 0.5))
    for entrance_set in entrance_sets:
        if entrance_set["gnss_entrance"] is None or entrance_set["shared_validation"]:
            continue
        style = ENTRANCE_SET_STYLES[entrance_set["role"]]
        set_text = entrance_set["label"]
        route = entrance_set["route"]
        connector, = axes.plot(
            route[:, 0], route[:, 1],
            color="yellow", linestyle=":", linewidth=2, marker="o", markersize=3, zorder=12,
        )
        add_layer(
            f"{pose_label}-to-GNSS entrance along trajectory: "
            f"{entrance_set['rear_axle_distance']:.2f} m",
            connector,
        )
        entrance_marker = axes.scatter(
            [entrance_set["gnss_entrance"][0]], [entrance_set["gnss_entrance"][1]],
            marker="X", s=120, color=style["connector"], edgecolors="black", zorder=13,
        )
        add_layer("GNSS entrance point", entrance_marker)
    if enable_chassis_exclusion:
        label = "Chassis exclusion (frame pose)"
        chassis_line, = axes.plot(
            chassis[:, 0], chassis[:, 1], color="magenta", linestyle="--",
            linewidth=2, zorder=8, label=label,
        )
        add_layer(label, chassis_line)
        xlim, ylim = axes.get_xlim(), axes.get_ylim()
        axes.set_xlim(min(xlim[0], chassis[:, 0].min()), max(xlim[1], chassis[:, 0].max()))
        axes.set_ylim(min(ylim[0], chassis[:, 1].min()), max(ylim[1], chassis[:, 1].max()))
    heading = result["gnss_heading"]

    # EoR segment starts and end-of-row points
    ends = result["end_of_row_xyz"]
    if result["end_of_row_line_fit"] is not None:
        line = result["end_of_row_line_fit"]["line_xy"]
        eor_line, = axes.plot(line[:, 0], line[:, 1], color="orange", linestyle="-",
                             linewidth=1.5, label="Fitted recorded EOR line")
        add_layer("Fitted recorded EOR line", eor_line)
    for points, marker, color, label in (
        (ends, "+", "darkorange", "Extended end-of-row locations"),
        (result["recorded_end_of_row_xyz"], "X", "darkorange", end_of_row_topic),
        (result["midpoints"], "D", "cyan", "Midpoints between end-of-row points"),
    ):
        if len(points):
            eor_points = axes.scatter(points[:, 0], points[:, 1], marker=marker, s=65,
                                      color=color, zorder=5, label=label)
            add_layer(label, eor_points)
    #%%
    # LiDAR field of view geometry
    lidar_origin, fov_rays = lidar_fov_geometry(gnss, heading, lidar_fov_angle_deg)
    lidar_offset = lidar_origin - np.array([gnss.x, gnss.y])
    label = f"LiDAR origin (1 m forward of {pose_label})"
    lidar_marker = axes.scatter(
        [lidar_origin[0]], [lidar_origin[1]], marker="o", s=40, color="cyan",
        zorder=6, label=label,
    )
    add_layer(label, lidar_marker)
    for index, ray in enumerate(fov_rays):
        length = min(
            (15.0 - np.sign(component) * displacement) / abs(component)
            for component, displacement in zip(ray, lidar_offset) if abs(component) > 1e-12
        )
        endpoint = lidar_origin + length * ray
        fov_line, = axes.plot(
            [lidar_origin[0], endpoint[0]], [lidar_origin[1], endpoint[1]], color="cyan",
            linestyle="-", linewidth=2, zorder=5,
            label=f"LiDAR {lidar_fov_angle_deg:g} deg field of view" if index == 0 else None,
        )
        add_layer(f"LiDAR {lidar_fov_angle_deg:g} deg field of view", fov_line)

    # End-of-row limits
    origin, direction = result["origin"], result["direction"]
    normal = np.array([-direction[1], direction[0]])
    if len(ends) >= 2:
        order = np.argsort((ends[:, :2] - origin) @ normal, kind="stable")
        end_line = ends[order, :2]
        for offset, color, label in (
            (-start_point_max_end_of_row_distance, "lime",
             f"Before end-of-row: {start_point_max_end_of_row_distance:g} m (start-distance guide)"),
            (MAX_DISTANCE_AFTER_END_OF_ROW, "orangered",
             f"After end-of-row: {MAX_DISTANCE_AFTER_END_OF_ROW:g} m (cloud cutoff)"),
        ):
            limit_line = end_line + offset * direction
            limit, = axes.plot(
                limit_line[:, 0], limit_line[:, 1], color=color, linestyle="--",
                linewidth=1, zorder=5, label=label,
            )
            add_layer(label, limit)

    # end of row x axes
    all_xy = np.vstack((xyz[:, :2], ends[:, :2]))
    if len(all_xy):
        along = (all_xy - origin) @ direction
        extent = np.array([along.min() - 1, along.max() + 1])
        for index, boundary in enumerate(result["boundaries"]):
            line = origin + boundary * normal + extent[:, None] * direction
            axis_line, = axes.plot(line[:, 0], line[:, 1], color="gray", linestyle="--",
                                   linewidth=1, alpha=1.0,
                                   label="End-of-row local X-axis" if index == 0 else None)
            add_layer("End-of-row local X-axis", axis_line)


    # RANSAC individual line fits and rejected points
    for key, color, style, width, label in (
        ("individual_fits", "deepskyblue", "--", 1.5, "Individual RANSAC fits"),
        ("common_fits", "yellow", "-", 2.5, "Point-weighted common-heading fits"),
    ):
        if key=="individual_fits":
            labeled = False
            for fit in result[key][:result["fit_count"]]:
                if fit is not None:
                    line = fit["line_xy"]
                    fit_line, = axes.plot(line[:, 0], line[:, 1], color="red", linestyle="-",
                                          linewidth=3, zorder=4, label=None if labeled else label)
                    add_layer(label, fit_line)
                    labeled = True

    rejected = result["ransac_outliers"]
    if len(rejected):
        rejected_markers = axes.scatter(rejected[:, 0], rejected[:, 1], s=1, color="red",
                                        alpha=0.6, zorder=4, label="Rejected points")
        add_layer("Rejected points", rejected_markers)


    # Common RANSAC
    for key, color, style, width, label in (
        ("individual_fits", "deepskyblue", "--", 1.5, "Individual RANSAC fits"),
        ("common_fits", "yellow", "-", 2.5, "Point-weighted common-heading fits"),
    ):
        if key=="common_fits":
            labeled = False
            for fit in result[key][:result["fit_count"]]:
                if fit is not None:
                    line = fit["line_xy"]
                    fit_line, = axes.plot(line[:, 0], line[:, 1], color="yellow", linestyle="-",
                                          linewidth=3, zorder=4, label=None if labeled else label)
                    add_layer(label, fit_line)
                    labeled = True

    boundary_label = "First-fit inlier boundaries (common heading)"
    labeled = False
    midpoint_label = "Boundary start-side midpoint"
    midpoint_labeled = False
    boundary_midpoints = {}
    for index, boundary_lines in sorted(boundary_lines_by_index.items()):
        for line in boundary_lines:
            boundary_line, = axes.plot(
                line[:, 0], line[:, 1], color="violet", linestyle="--",
                linewidth=2, zorder=5, label=None if labeled else boundary_label,
            )
            add_layer(boundary_label, boundary_line)
            labeled = True
        if index < result["fit_count"]:
            midpoint = boundary_start_midpoint_xy(boundary_lines, starts_by_index[index])
            boundary_midpoints[index] = midpoint
            point = axes.scatter(
                midpoint[0], midpoint[1], marker="o", s=95, color="deepskyblue",
                edgecolors="black", linewidths=0.8, zorder=7,
                label=None if midpoint_labeled else midpoint_label,
            )
            text = axes.annotate(
                f"M{index}", midpoint, xytext=(5, -12), textcoords="offset points",
                color="deepskyblue", zorder=7,
            )
            add_layer(midpoint_label, point, text)
            midpoint_labeled = True


    # start of vines
    for density, color, marker, label in (
        (True, "lime", "P", "Segment starts passing density filter"),
        (False, "orange", "X", "Densest-point fallback starts"),
    ):
        selected = [entry for entry in result["segment_starts"] if entry[3] == density]
        if selected:
            points = np.asarray([entry[1] for entry in selected])
            start_markers = axes.scatter(points[:, 0], points[:, 1], marker=marker, s=110,
                                         color=color, edgecolors="black", zorder=6, label=label)
            add_layer(label, start_markers)
            for index, point, _, _ in selected:
                annotation = axes.annotate(str(index), point[:2], xytext=(5, 5),
                                           textcoords="offset points", color=color, zorder=7)
                add_layer(label, annotation)


    projected_midpoints = {}
    if final_start_line is not None:
        projected_midpoints = {
            index: project_point_onto_line_xy(point, final_start_line["line_xy"])
            for index, point in boundary_midpoints.items()
        }
    elif boundary_midpoints:
        log_print("Boundary midpoint projections unavailable: final SOR line is unavailable.")

    # EOR-angle SOR line through the anchor start
    if final_start_line is not None:
        sor_origin = final_start_line["origin"]
        sor_direction = final_start_line["direction"]
        sor_lower, sor_upper = -sor_plot_extension_distance, sor_plot_extension_distance
        if projected_midpoints:
            projections = (np.asarray(list(projected_midpoints.values())) - sor_origin) @ sor_direction
            sor_lower = min(sor_lower, float(projections.min()))
            sor_upper = max(sor_upper, float(projections.max()))
        plotted_line = np.vstack((
            sor_origin + sor_lower * sor_direction, sor_origin + sor_upper * sor_direction,
        ))
        plotted_label = (
            f"EOR-angle SOR line (segment {final_start_line['anchor_segment_index']}, "
            + ("extended for projected midpoints)" if projected_midpoints
               else f"+/-{sor_plot_extension_distance:g} m)")
        )
        sor_plot_line, = axes.plot(
            plotted_line[:, 0], plotted_line[:, 1],
            color="white", linestyle="-.", linewidth=2.5, zorder=5, label=plotted_label,
        )
        add_layer(plotted_label, sor_plot_line)
        xlim, ylim = axes.get_xlim(), axes.get_ylim()
        axes.set_xlim(min(xlim[0], plotted_line[:, 0].min()),
                      max(xlim[1], plotted_line[:, 0].max()))
        axes.set_ylim(min(ylim[0], plotted_line[:, 1].min()),
                      max(ylim[1], plotted_line[:, 1].max()))

    projected_label = "Boundary midpoints projected onto SOR"
    for index, point in projected_midpoints.items():
        original = boundary_midpoints[index]
        connector, = axes.plot(
            [original[0], point[0]], [original[1], point[1]],
            color="orange", linestyle=":", linewidth=1.5, zorder=10,
        )
        marker = axes.scatter(
            point[0], point[1], marker="X", s=90, color="orange",
            edgecolors="black", linewidths=0.7, zorder=11,
        )
        annotation = axes.annotate(
            f"P{index}", point, xytext=(5, 5), textcoords="offset points",
            color="orange", zorder=11,
        )
        add_layer(projected_label, marker, connector, annotation)

    if final_start_line is not None:
        anchor = final_start_line["origin"]
        label = f"SOV rotation anchor (segment {final_start_line['anchor_segment_index']})"
        anchor_marker = axes.scatter(
            [anchor[0]], [anchor[1]], marker="o", s=260, facecolors="none",
            edgecolors="magenta", linewidths=2.5, zorder=12, label=label,
        )
        add_layer(label, anchor_marker)

    for index, fit_entrances in sorted(segment_fit_entrances.items()):
        crossing = fit_entrances["anchor_xy"]
        label = f"SOR/fit crossing (segment {index})"
        marker = axes.scatter([crossing[0]], [crossing[1]], marker="x", s=95,
                              color="orange", linewidths=2, zorder=13)
        annotation = axes.annotate(f"F{index}", crossing, xytext=(5, 5),
                                   textcoords="offset points", color="orange", zorder=13)
        add_layer(label, marker, annotation)
        points = fit_entrances["points_xy"]
        label = f"Fit-crossing path entrances (segment {index})"
        markers = axes.scatter(points[:, 0], points[:, 1], marker="o", s=48,
                               facecolors="none", edgecolors="orange", linewidths=1.5,
                               zorder=9, label=label)
        add_layer(label, markers)
        for point in points:
            annotation = axes.annotate(
                f"p{index}", point, xytext=(5, -11), textcoords="offset points",
                color="orange", fontsize=8, zorder=12,
            )
            add_layer(label, annotation)

    for entrance_set in entrance_sets:
        (entrances_s, row_lines_s, validation_s, gnss_entrance_s, rear_axle_distance_s, route_s,
         selected_trajectory_s, trajectory_fit_s, fit_distance_s, displayed_fit_s,
         signed_distances_s) = (entrance_set[key] for key in ENTRANCE_SET_KEYS)
        style = ENTRANCE_SET_STYLES[entrance_set["role"]]
        set_text = entrance_set["label"]
        role_text = "anchor" if entrance_set["role"] == "anchor" else "second"
        if entrances_s is not None and len(entrances_s["points_xy"]):
            points = entrances_s["points_xy"]
            entrance_label = f"Path entrances ({set_text}, {role_text})"
            markers = axes.scatter(
                points[:, 0], points[:, 1], marker=style["marker"], s=85, color=style["entrance"],
                edgecolors="black", zorder=8, label=entrance_label,
            )
            add_layer(entrance_label, markers)
            segment_label = f"S{entrance_set['segment_index']}"
            label_offset = (5, 6) if entrance_set["role"] == "anchor" else (5, -12)
            for point in points:
                annotation = axes.annotate(
                    segment_label, point, xytext=label_offset, textcoords="offset points",
                    color=style["entrance"], fontsize=8, fontweight="bold", zorder=12,
                )
                add_layer(entrance_label, annotation)
            if entrance_set["role"] == "second":
                reference = entrances_s["anchor_xy"]
                reference_marker = axes.scatter(
                    [reference[0]], [reference[1]], marker="x", s=110, color=style["entrance"],
                    linewidths=2.5, zorder=12,
                )
                add_layer(f"Path entrance reference: SOR crossing with {set_text}", reference_marker)
            label = f"Entrance lines into rows ({set_text}, {entrance_line_length:g} m)"
            for line in row_lines_s:
                row_line, = axes.plot(
                    line[:, 0], line[:, 1], color=style["entrance"], linestyle="-",
                    linewidth=2, zorder=7, label=label,
                )
                add_layer(label, row_line)
            xlim, ylim = axes.get_xlim(), axes.get_ylim()
            axes.set_xlim(min(xlim[0], row_lines_s[:, :, 0].min()),
                          max(xlim[1], row_lines_s[:, :, 0].max()))
            axes.set_ylim(min(ylim[0], row_lines_s[:, :, 1].min()),
                          max(ylim[1], row_lines_s[:, :, 1].max()))

    for entrance_set in entrance_sets:
        entrance_validation_s = entrance_set["validation"]
        if entrance_validation_s is None:
            continue
        style = ENTRANCE_SET_STYLES[entrance_set["role"]]
        set_text = entrance_set["label"]
        selected_line = entrance_validation_s["entrance_line_xy"]
        gnss_point = entrance_set["gnss_entrance"]
        selected, = axes.plot(selected_line[:, 0], selected_line[:, 1],
                              color="white", linewidth=3, zorder=9)
        add_layer(f"Selected entrance line ({set_text})", selected)
        if gnss_point is not None:
            point_label = (f"Entrance-to-GNSS entrance: "
                           f"{entrance_validation_s['entrance_to_gnss_entrance_distance_m']:.2f} m ({set_text})")
            point_match, = axes.plot(
                [selected_line[0, 0], gnss_point[0]], [selected_line[0, 1], gnss_point[1]],
                color=style["entrance"], linestyle=":", linewidth=2, marker="o", markersize=4, zorder=11,
            )
            add_layer(point_label, point_match)

    legend = add_interactive_legend(figure, axes, layers)
    legend.set_bbox_to_anchor((0, 1), transform=legend_axes.transAxes)
    figure.canvas.draw()
    legend_bottom = legend.get_window_extent().transformed(legend_axes.transAxes.inverted()).y0
    fits = result["common_fits"][:result["fit_count"]]
    line_distances = {}
    for index, (first, second) in enumerate(zip(fits, fits[1:])):
        if first is None or second is None:
            continue
        direction = first["direction"] / np.linalg.norm(first["direction"])
        normal = np.array([-direction[1], direction[0]])
        distance = abs((second["origin"] - first["origin"]) @ normal)
        line_distances[index] = float(distance)
    midpoint_distances = []
    for index in sorted(boundary_midpoints):
        if index + 1 in boundary_midpoints:
            distance = float(np.linalg.norm(boundary_midpoints[index + 1] - boundary_midpoints[index]))
            midpoint_distances.append({
                "segment_indices": [index, index + 1],
                "distance_m": distance,
            })
    projected_distances = []
    for index in sorted(projected_midpoints):
        if index + 1 in projected_midpoints:
            projected_distances.append({
                "segment_indices": [index, index + 1],
                "distance_m": float(np.linalg.norm(projected_midpoints[index + 1] - projected_midpoints[index])),
            })
    midpoint_by_index = {item["segment_indices"][0]: item["distance_m"] for item in midpoint_distances}
    projected_by_index = {item["segment_indices"][0]: item["distance_m"] for item in projected_distances}
    indices = sorted(set(line_distances) | set(midpoint_by_index) | set(projected_by_index))
    def format_distance(values, index):
        return f"{values[index]:.3f}" if index in values else "--"
    adjacent_distances = (
        "Adjacent distances (m)\nYellow: perpendicular XY; points: straight-line XY\n"
        f"{'Segments':<8}{'Yellow':>9}{'Midpoint':>10}{'Projected':>11}\n"
        + ("\n".join(
            f'{f"{index}-{index + 1}":<8}{format_distance(line_distances, index):>9}'
            f"{format_distance(midpoint_by_index, index):>10}"
            f"{format_distance(projected_by_index, index):>11}"
            for index in indices
        ) if indices else "No adjacent distances available")
    )
    width_report = (
        "Boundary widths (perpendicular XY)\n"
        + ("\n".join(f"Segment {index}: {width:.3f} m"
                     for index, width in sorted(boundary_widths.items()))
           if boundary_widths else "No boundary widths available")
    )
    angle_report = (
        "Into-row least-squares fit to yellow common heading (smaller XY angle)\n"
        + (f"{heading_angle['angle_deg']:.2f} deg "
           f"(reference: segment {heading_angle['segment_index']})"
           if heading_angle is not None else "Angle unavailable")
    )
    legend_axes.text(
        0, legend_bottom - 0.03, adjacent_distances,
        transform=legend_axes.transAxes, ha="left", va="top", fontsize=14, fontfamily="monospace",
    )
    frame_summary["boundary_start_midpoints"] = [
        {"segment_index": index, "position_xy": point,
         "endpoint_reference": "retained_start"}
        for index, point in sorted(boundary_midpoints.items())
    ]
    frame_summary["boundary_widths"] = [
        {"segment_index": index, "width_m": width}
        for index, width in sorted(boundary_widths.items())
    ]
    frame_summary["adjacent_boundary_midpoint_distances"] = midpoint_distances
    frame_summary["boundary_midpoints_projected_onto_sor"] = (
        [{"segment_index": index, "position_xy": point}
         for index, point in sorted(projected_midpoints.items())]
        if final_start_line is not None else None
    )
    frame_summary["adjacent_projected_midpoint_distances"] = (
        projected_distances if final_start_line is not None else None
    )

    if save_path is not None:
        figure.savefig(save_path)
        save_frame_inspection(
            inspection_folder / Path(save_path).with_suffix(".npz").name,
            figure, axes, layers,
            {"plot2": camera_axes if image_topic else None, "plot3": trajectory_axes,
             "plot4": trend_axes, "plot5": anchor_axes},
            adjacent_distances=f"{adjacent_distances}\n\n{width_report}\n\n{angle_report}",
        )
        save_segment_start_neighborhoods(
            neighborhood_folder / Path(save_path).name, result, timestamp_seconds,
            1.0, entrance_validation, start_point_neighbor_radius,
        )
    run_summary["frames"].append(frame_summary)
    write_run_summary(summary_path, run_summary)
    save_entrance_position_table(entrance_table_path, run_summary["frames"])
    if show_plot:
        from IPython.display import display
        display(figure.canvas)
    else:
        plt.close(figure)

save_entrance_distance_trend(
    results_folder / "entrance_distance_over_time.png",
    run_summary["frames"], pose_label, time_base,
)
