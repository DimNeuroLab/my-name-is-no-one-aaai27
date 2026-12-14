import os
import time
import pandas as pd
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import traceback  # added

from experiment.experiment_utils import ExperimentVariations, ExperimentVariation
from experiment.agent.agent import Agent
from experiment.task.analysis.analysis_runner import run_analysis
from experiment.task.task import Task
from experiment.utils.logger import Logger


def run_trial(trial_config: ExperimentVariation, trial_id: str) -> dict:
    agent = Agent(strategy=trial_config.strategy, 
                  model_config=trial_config.model)
    task = Task(trial_id, 
                task_desc_id=trial_config.task_desc_id,
                graph_naming=trial_config.graph_naming,
                graph_description_order = trial_config.graph_description_order)
    results = agent.solve(task, trial_config.output_format).to_json()
    results.update({"trialID": trial_id, "model_config": trial_config.model.get_model_info()})
    return results


def run_exp_variation(exp_var: ExperimentVariation):

    all_results = []
    errors = 0

    for trial_id in tqdm(exp_var.trial_ids):
        try:
            results = run_trial(exp_var, trial_id)
            all_results.append(results)
        except Exception as e:
            errors += 1
            print(f"[ERROR] Trial {trial_id}, task {exp_var.task_desc_id} failed: {e}")
            traceback.print_exc()

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(exp_var.results_path, index=False)
    print(f"[INFO] Completed variation with {len(all_results)} results; {errors} errors.")


def run_exp_variation_threaded(exp_var: ExperimentVariation, max_workers: int = 8):

    tasks_to_run = [trial_id for trial_id in exp_var.trial_ids]

    all_results = []
    submit_errors = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {}
        for trial_id in tasks_to_run:
            try:
                fut = executor.submit(run_trial, exp_var, trial_id)
                future_to_task[fut] = trial_id
            except Exception as e:
                submit_errors += 1
                print(f"[ERROR] Failed to submit Trial {trial_id}: {e}")
                traceback.print_exc()

        for future in tqdm(as_completed(future_to_task),
                           total=len(future_to_task),
                           desc=getattr(exp_var.strategy, "__name__", "strategy")):
            trial_id = future_to_task[future]
            try:
                results = future.result()
                all_results.append(results)
            except Exception as e:
                print(f"[ERROR] Trial {trial_id} failed: {e}")
                traceback.print_exc()

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(exp_var.results_path)
    print(f"[INFO] Completed threaded variation with {len(all_results)} results; {submit_errors} submit errors.")


def run_exp_variation_with_wait(exp_var: ExperimentVariation, wait_seconds: float = 5.0):

    all_results = []
    errors = 0

    for idx, trial_id in enumerate(tqdm(exp_var.trial_ids)):
        try:
            results = run_trial(exp_var, trial_id)
            all_results.append(results)
        except Exception as e:
            errors += 1
            print(f"[ERROR] Trial {trial_id}, task {exp_var.task_desc_id} failed: {e}")
            traceback.print_exc()

        if idx < len(exp_var.trial_ids) - 1 and wait_seconds > 0:
            time.sleep(wait_seconds)

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(exp_var.results_path, index=False)
    print(
        f"[INFO] Completed wait-based variation with {len(all_results)} results; "
        f"{errors} errors; wait_seconds={wait_seconds}."
    )



def run_main_experiment(
    exp_vars: ExperimentVariations,
    threaded: bool = True,
    max_workers: int = 8,
    analysis: bool = True,
    simple_analysis=False,
    wait_seconds_for_rate_limited: float = 5.0,
):

    logger = Logger(filename="experiment_failure.log")
    for exp_var in exp_vars.get_variations():
        try:
            model_name = str(exp_var.model.model if hasattr(exp_var.model, "model") else exp_var.model)
            use_wait_runner = "gemini" in model_name.lower()

            if threaded:
                if use_wait_runner:
                    run_exp_variation_with_wait(exp_var, wait_seconds=wait_seconds_for_rate_limited)
                else:
                    run_exp_variation_threaded(exp_var, max_workers=max_workers)
            else:
                if use_wait_runner:
                    run_exp_variation_with_wait(exp_var, wait_seconds=wait_seconds_for_rate_limited)
                else:
                    run_exp_variation(exp_var)
        except Exception as e:
            print(f"[ERROR] Variation run failed (model={exp_var.model.model}, strategy={exp_var.strategy.__name__}): {e}")
            logger.variation(idx=None, exp_var=exp_var, details=str(e))

        if analysis:
            try:
                run_analysis(exp_var, simple = simple_analysis)
            except Exception as e:
                print(f"[ERROR] Path analysis failed (model={exp_var.model.model}, strategy={exp_var.strategy.__name__}): {e}")
                logger.analysis(exp_var=exp_var, details=f"analysis_run_failed: {str(e)}")