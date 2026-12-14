"""Spatiotemporal feature extraction and caching exports."""

from motiongraph.features.cache import FeatureCache
from motiongraph.features.encoders import (
    LightweightCNNFrameEncoder,
    PretrainedVisualBackbone,
    SpatiotemporalFeatureExtractor,
    TemporalFeatureAggregator,
    TemporalPositionalEmbedding,
)
from motiongraph.features.motion import (
    compute_frame_difference_features,
    compute_optical_flow_features,
    extract_heuristic_motion_bundle,
)

__all__ = [
    "FeatureCache",
    "LightweightCNNFrameEncoder",
    "PretrainedVisualBackbone",
    "SpatiotemporalFeatureExtractor",
    "TemporalFeatureAggregator",
    "TemporalPositionalEmbedding",
    "compute_frame_difference_features",
    "compute_optical_flow_features",
    "extract_heuristic_motion_bundle",
]
