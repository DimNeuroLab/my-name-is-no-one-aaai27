import os
os.environ["DEBUG_MODEL_INTERACTION"] = "0"  # set to "1" to print every request and response

from experiment.experiment_configs import *
from experiment.experiment_utils import ExperimentVariations
from experiment.agent.planning_strategies import PredictStrategy, CoTStrategy
from experiment.experiment import run_main_experiment
from experiment.models import qwen, gpt41, gemini_flash, gpt4o_mini, gpt_oss, gpt_oss_large, gpt5_mini, o3, llama4

with open("experiment/task/thinkahead_maps/maps_main_exp.txt") as f:
    trial_ids = f.read().split()

# ── Model ─────────────────────────────────────────────────────────────────────

model = gpt41()
# model = gpt41()

# ── Experiment ────────────────────────────────────────────────────────────────
exp_vars = ExperimentVariations(
    models=[model],
    strategies=[CoTStrategy],
    graph_namings=[GraphNaming.NAMES_NAMING],
    graph_description_orders=[GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES],
    task_desc_ids=[TaskDescriptionID.SEVEN, TaskDescriptionID.EIGHT, TaskDescriptionID.NINE],#[TaskDescriptionID.ZERO, TaskDescriptionID.TWO, TaskDescriptionID.THREE, TaskDescriptionID.FOUR, TaskDescriptionID.FIVE, TaskDescriptionID.SIX, TaskDescriptionID.SEVEN, TaskDescriptionID.EIGHT, TaskDescriptionID.NINE],
    trial_ids=trial_ids[:],
)

if __name__ == "__main__":
    run_main_experiment(exp_vars, threaded=True, max_workers=8)
