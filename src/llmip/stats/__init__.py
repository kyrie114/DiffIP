"""Statistical verdict primitives: EAPT label-permutation tests, IUT gate, jury decisions, threshold voting."""

from .decision import (
    MetricVote,
    Verdict,
    control_lower_bound,
    decide,
    threshold_from_control,
)

__all__ = [
    "MetricVote",
    "Verdict",
    "control_lower_bound",
    "decide",
    "threshold_from_control",
]
