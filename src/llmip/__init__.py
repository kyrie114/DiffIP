"""LLMIP: Representation fingerprinting for Large Language Models.

Attention-free, weight-free post-hoc lineage tracing via paired perturbation geometry.
Historical code names (``diffip``, ``DiffIPMetric``, ``DIFFIP_*``) are retained for
environment compatibility.
"""

from .core.dynamic import DynamicAlignmentResult, align_local_distances
from .core.metric import DiffIPMetric
from .core.preprocessing import ProjectionResult, project_sequences
from .core.reversion import fit_step_alignment
from .core.scoring import (
    BlockDistanceScore,
    distance_from_result,
    distance_from_similarities,
)
from .stats.decision import (
    MetricVote,
    Verdict,
    control_lower_bound,
    decide,
    threshold_from_control,
)
from .utils.types import DiffIPResult, StepAlignmentResult

def __getattr__(name: str):
    if name in ("LLMRepresentationCollector", "CollectedRepresentations"):
        from llm_transfer import llm as _llm
        return getattr(_llm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BlockDistanceScore",
    "DiffIPMetric",
    "DiffIPResult",
    "DynamicAlignmentResult",
    "MetricVote",
    "ProjectionResult",
    "StepAlignmentResult",
    "Verdict",
    "align_local_distances",
    "control_lower_bound",
    "decide",
    "distance_from_result",
    "distance_from_similarities",
    "fit_step_alignment",
    "project_sequences",
    "threshold_from_control",
    "LLMRepresentationCollector",
    "CollectedRepresentations",
]

__version__ = "0.1.0"
