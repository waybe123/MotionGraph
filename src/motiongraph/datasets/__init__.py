"""Dataset management, splitting, validation, and synthetic data generation."""

from motiongraph.datasets.analysis import DatasetReport, validate_and_analyze_dataset
from motiongraph.datasets.dataset import SyntheticActionGenerator, VideoClipDataset
from motiongraph.datasets.manifest import (
    infer_source_group,
    load_csv_manifest,
    load_dataset,
    load_folder_dataset,
    load_json_manifest,
    save_json_manifest,
)
from motiongraph.datasets.splitting import assert_no_source_leakage, split_records_group_disjoint

__all__ = [
    "DatasetReport",
    "SyntheticActionGenerator",
    "VideoClipDataset",
    "assert_no_source_leakage",
    "infer_source_group",
    "load_csv_manifest",
    "load_dataset",
    "load_folder_dataset",
    "load_json_manifest",
    "save_json_manifest",
    "split_records_group_disjoint",
    "validate_and_analyze_dataset",
]
