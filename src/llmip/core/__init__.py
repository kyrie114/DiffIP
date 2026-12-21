"""Core fingerprinting algorithms: PCA projection, ALS Procrustes reversion, DP alignment."""

from .dynamic import DynamicAlignmentResult, align_local_distances
from .metric import DiffIPMetric
from .preprocessing import ProjectionResult, project_sequences
from .reversion import fit_step_alignment
from .scoring import (
    BlockDistanceScore,
    distance_from_result,
    distance_from_similarities,
)

__all__ = [
    "BlockDistanceScore",
    "DiffIPMetric",
    "DynamicAlignmentResult",
    "ProjectionResult",
    "align_local_distances",
    "distance_from_result",
    "distance_from_similarities",
    "fit_step_alignment",
    "project_sequences",
]
