from pathlib import Path

from ruamel.yaml import YAML


def validate_bag_input(mcap_file_path, metadata_path):
    """Validate a selected MCAP against ROS 2 bag metadata without opening other files."""
    mcap_path = Path(mcap_file_path)
    metadata_file = Path(metadata_path)
    if not mcap_path.is_file() or mcap_path.suffix.lower() != ".mcap":
        raise ValueError(f"MCAP file does not exist or is not an .mcap file: {mcap_path}")
    if not metadata_file.is_file():
        raise ValueError(f"Bag metadata file does not exist: {metadata_file}")

    with metadata_file.open("r", encoding="utf-8") as file:
        metadata = YAML(typ="safe").load(file)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("rosbag2_bagfile_information"), dict):
        raise ValueError(f"Invalid ROS 2 bag metadata: {metadata_file}")
    bag_info = metadata["rosbag2_bagfile_information"]
    paths = bag_info.get("relative_file_paths")
    if bag_info.get("storage_identifier") != "mcap" or not isinstance(paths, list):
        raise ValueError(f"Metadata does not describe an MCAP recording: {metadata_file}")
    if not all(isinstance(path, str) for path in paths):
        raise ValueError(f"Invalid file list in bag metadata: {metadata_file}")
    if sum(Path(path).name == mcap_path.name for path in paths) != 1:
        raise ValueError(f"MCAP file {mcap_path.name} is not uniquely listed in {metadata_file}")
    return mcap_path
