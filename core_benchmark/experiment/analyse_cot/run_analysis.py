from experiment.agent.planning_strategies import CoTStrategy
from experiment.experiment_utils import ExperimentVariation, ExperimentVariations
from experiment.analyse_cot.cot_analysis import analyze_cot_batch
from experiment.experiment_configs import *



if __name__ == "__main__":

    exp_vars = ExperimentVariations(
        models=[Model.GPT41],
        strategies=[CoTStrategy],
        task_desc_ids= [TaskDescriptionID.ZERO]
        )
    
    for var in exp_vars.get_variations():
        analyze_cot_batch(var)