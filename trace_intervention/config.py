"""Shared constants for the trace-intervention experiment.

Every default here is chosen to match an existing part of the project so the
new runs are comparable with the archived GPT-4.1 CoT results:

* ``MODEL``/``TEMPERATURE``/``MAX_OUTPUT_TOKENS`` reproduce the stored
  ``model_config`` of the archived runs (temperature 0.1, 20,000 tokens).
  The 20,000-token budget matters: reaching it is itself an outcome here, so a
  smaller budget would manufacture production collapses.
* ``PREFIX_TOKEN_BUDGET`` is the earliest prefix budget at which the project's
  own trajectory analysis finds a Names-versus-Numeric process difference.
* ``GRAPH_ORDER`` is the serialization the archived main runs used.
"""

from __future__ import annotations

from pathlib import Path

from experiment.experiment_configs import GraphDescriptionOrder

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SIMULATION = RESULTS / "_simulation"

SEED = 20_260_724

MODEL = "gpt-4.1-2025-04-14"
TEMPERATURE = 0.1
MAX_OUTPUT_TOKENS = 20_000
REQUEST_TIMEOUT_SECONDS = 900
GRAPH_ORDER = GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES

NAMINGS = ("random_naming", "names_naming")
DISPLAY_NAMES = {"random_naming": "Numeric", "names_naming": "Names"}

# Cut the stored trace at this many o200k tokens, then back off to the nearest
# sentence boundary so the inserted segment reads as ordinary continuation.
#
# 768 is chosen from the project's own prefix trajectory
# (`analysis/mechanism_experiments/results/unified_prefix_trajectory.csv`).
# The immediate-repeat difference between Names and Numeric is null at 256
# (Holm p=.81) and at 512 (+.002, CI [-.022, .029], Holm p=.81); it emerges at
# 768 (+.030, CI [.013, .049], Holm p=.003) and persists at 1,024 (+.032).
# Editing at 512 would intervene where the paper reports no process difference.
# 768 is the earliest budget where the phenomenon exists, which also keeps the
# most sources: requiring a trace longer than the budget preferentially removes
# short successful Numeric runs, so a smaller budget discards less of the very
# effect under study (pool reward gap -.039 at 768 versus -.028 at 1,024).
PREFIX_TOKEN_BUDGET = 768
PREFIX_BOUNDARY_LOOKBACK = 240
# A source must have meaningfully more trace than the budget, otherwise the
# "prefix" is the whole trace and there is nothing left to continue.
MIN_TRACE_TOKENS = 1_000

# Every inserted segment within one source is padded to a common token target.
MIN_INTERVENTION_TOKENS = 90
INTERVENTION_TOKEN_TOLERANCE = 10

# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------
#
# The design is a 2x2 of paired contrasts around one control:
#
#   recurrence_injection / state_anchor
#       Identical underlying content (the trace's own most recent candidate),
#       restated in loop form versus state form. Both are informationally null
#       given the prefix, so their difference isolates *sequential form*.
#
#   false_connection / partial_rescue
#       Character-for-character identical sentences that differ only in which
#       node is named, and therefore only in truth value. The pilot showed the
#       hint cannot change behaviour (the unaided model already makes that move
#       ~90% of the time), so partial_rescue is the truth-matched twin: it shows
#       whether the model's challenge response is specific to falsehood rather
#       than to insertion as such.
#
# ``none`` inserts nothing at all. It measures the effect of the neutral filler
# itself and checks whether plain continuation from a 768-token
# prefix still reproduces the Names-versus-Numeric reward gap.

BRANCH_CONTROL = "control"
BRANCHES = (
    "none",
    BRANCH_CONTROL,
    "recurrence_injection",
    "state_anchor",
    "false_connection",
    "partial_rescue",
)
CONTRAST_BRANCHES = tuple(b for b in BRANCHES if b != BRANCH_CONTROL)

CONTINUATION_PROMPT = (
    "Carry on from exactly where the reasoning above stops. Do not restart it "
    "and do not summarise what is already written. When the reasoning is "
    "finished, give `[[ ## solution_path ## ]]` followed by the path as a "
    "list, then `[[ ## completed ## ]]`."
)

REASONING_HEADER = "[[ ## reasoning ## ]]"

# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------
#
# Holm correction is applied within (summary_type, family, outcome) across the
# five branch contrasts. Families are declared here rather than chosen after
# seeing results. They are a priori contrasts of primary interest; the
# analysis was not pre-registered.

PRIMARY_OUTCOMES = ("reward",)
SECONDARY_OUTCOMES = ("success", "unusable", "truncated", "valid_path_ratio")
PROCESS_OUTCOMES = (
    "continuation_candidate_count",
    "continuation_adjacent_repeat_fraction",
    "continuation_repetition_fraction",
    "continuation_tokens",
)
MANIPULATION_OUTCOMES = (
    "false_edge_engaged",
    "false_edge_denied",
    "hint_edge_denied",
    "default_move_taken",
    "false_edge_uptake",
    "false_edge_in_answer",
    "hint_edge_uptake",
    "hint_edge_in_answer",
    "anchor_prefix_retained",
    "injected_candidate_repeated",
)

OUTCOME_FAMILY = {
    **{name: "primary" for name in PRIMARY_OUTCOMES},
    **{name: "secondary" for name in SECONDARY_OUTCOMES},
    **{name: "process" for name in PROCESS_OUTCOMES},
    **{name: "manipulation" for name in MANIPULATION_OUTCOMES},
}
ALL_OUTCOMES = tuple(OUTCOME_FAMILY)

# Outcomes where a higher value is the *worse* planning result. Only used for
# report wording, never for the arithmetic.
HIGHER_IS_WORSE = frozenset(
    {"unusable", "truncated", "continuation_adjacent_repeat_fraction"}
)

# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------

# The task's own 3 x 3 design: grid size x planning depth.
# 4 pairs per cell x 9 cells x 2 representations x 6 branches x 1 replicate
# = 432 calls. Pairs buy more paired power than replicates do, and at
# temperature 0.1 within-cell sampling noise is small, so the default spends
# the budget on pairs.
DEFAULT_PAIRS_PER_CELL = 4
DEFAULT_REPLICATES = 1

# Refuse to launch a run larger than this without an explicit override.
MAX_CALLS_DEFAULT = 600

BOOTSTRAP_ITERATIONS = 20_000
PERMUTATION_ITERATIONS = 20_000

# Only the within-prefix contrasts are powered enough to carry a claim. The
# cross-representation summaries are reported as descriptive: the reward gap
# among analysable traces is roughly 4 points, and no design that fits in this
# archive can detect an interaction that small. See the README.
CONFIRMATORY_SUMMARY_TYPES = ("within_representation",)
