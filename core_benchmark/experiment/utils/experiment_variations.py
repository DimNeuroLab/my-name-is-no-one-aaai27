"""Backward-compatible aliases for experiment variation classes.

Some environments import these from ``experiment.utils.experiment_variations``.
The canonical implementation lives in ``experiment.experiment_utils``.
"""

from experiment.experiment_utils import ExperimentVariation, ExperimentVariations

__all__ = ["ExperimentVariation", "ExperimentVariations"]
