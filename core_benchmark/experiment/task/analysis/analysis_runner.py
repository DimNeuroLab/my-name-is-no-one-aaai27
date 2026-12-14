import json
import os
import traceback
import pandas as pd
from typing import List
from tqdm.auto import tqdm
from collections import Counter

from experiment.experiment_configs import PROJECT_ROOT
from experiment.task.analysis.analysis_metrics import Metrics
from experiment.experiment_utils import ExperimentVariation, GraphNaming, OutputFormat, Model
from experiment.task.analysis.other_analysis import path_until_first_backtrack
from experiment.task.task import Task
from experiment.utils.parsing import parse_name_dict, parse_name_path, parse_path, parse_dict
from experiment.utils.logger import Logger

def run_analysis(config: ExperimentVariation, simple: bool = False):

    df = pd.read_csv(config.results_path)

    assessments = []
    logger = Logger(filename="analysis_failure.log")

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            trial_id = row['trialID']

            # Perform path analysis
            if config.graph_naming in [GraphNaming.RANDOM_NAMING, GraphNaming.OPTIMAL_NAMING, GraphNaming.ORIGINAL_NAMING]:
                analyzer = Task(trial_id,
                                graph_naming=config.graph_naming,
                                graph_description_order=config.graph_description_order).analyzer
                if config.output_format == OutputFormat.IDS:
                    parsed_path = parse_path(row["path"])
                elif config.output_format == OutputFormat.IDS_AND_AVAILABLE_ACTIONS:
                    parsed_path = list(parse_dict(row["path"]).keys())
                else:
                    raise ValueError("Unknown output format")

            elif config.graph_naming == GraphNaming.NAMES_NAMING:
                parts = config.input_map_dir.split(os.sep)
                parts[-2] = GraphNaming.RANDOM_NAMING.value
                analyzer = Task(trial_id,
                                graph_naming=GraphNaming.ORIGINAL_NAMING, # here analyze with original maps (where names is based on)
                                graph_description_order=config.graph_description_order).analyzer

                if config.output_format == OutputFormat.IDS:
                    parsed_path = parse_name_path(row["path"])
                elif config.output_format == OutputFormat.IDS_AND_AVAILABLE_ACTIONS:
                    parsed_path = parse_name_dict(row["path"])
                else:
                    raise ValueError("Unknown output format")
            else:
                raise ValueError("Unknown graph naming convention")

            if parsed_path == None:
                path_analysis_metrics = analyzer.empty_path_analysis_metrics()
                # Log variation and trial info when no path is parsed
                logger.analysis(
                    exp_var=config,
                    details=f"row={idx} | TrialID={trial_id} | parsed_path is None"
                )
                
            else:
                if len(parsed_path) > 100:
                    parsed_path = parsed_path[:100]
                if config.model == Model.SUBJECTS:
                    parsed_path = path_until_first_backtrack(parsed_path)
                path_analysis_metrics = analyzer.analyze_path(parsed_path, simple)

            # For Cogeneration:
            if config.output_format == OutputFormat.IDS_AND_AVAILABLE_ACTIONS and config.graph_naming != GraphNaming.NAMES_NAMING:

                belief_actions = parse_dict(row["path"])
                valid_path = path_analysis_metrics[Metrics.valid_path_segment]
                true_avail_actions = path_analysis_metrics[Metrics.available_moves_valid_path]
                true_neighbors = path_analysis_metrics[Metrics.neighbors_valid_path]
        
                try:
                    eval_belief = ids_actions_analysis(belief_actions, true_neighbors, true_avail_actions, valid_path)
                except Exception as e:
                    print(f"Error in ids_actions_analysis: {e}")
                    eval_belief = None

                path_analysis_metrics["eval_belief_actions"] = eval_belief

            metrics_dict = path_analysis_metrics.to_dict() if hasattr(path_analysis_metrics, "to_dict") else path_analysis_metrics

            metrics_dict.update({
                "TrialID": trial_id,
                "invalid_path_format": parsed_path is None
            })

            assessments.append(metrics_dict)

        except Exception as e:
            trial_str = row.get('trialID', 'unknown')
            msg = f"[ERROR] Analysis failure at row={idx}, TrialID={trial_str}: {e}"
            print(msg)
            traceback.print_exc()
            logger.analysis(
                exp_var=config,
                details=f"row={idx} | TrialID={trial_str} | error: {str(e)}"
            )


    df = pd.DataFrame(assessments)
    df.to_csv(config.analysis_path, index=False)
    print(f"[INFO] Saved analysis at {config.analysis_path}")





def ids_actions_analysis(belief_actions: dict, true_neighbors: dict, true_connections: dict, path: list) -> dict:

    eval_path = {}
    visited_nodes = set(path[:0])

    for i, node in enumerate(path):
        a = belief_actions.get(node, [])
        b = true_connections.get(node, [])
        c = true_neighbors.get(node, [])

        # Correct edges (intersection)
        intersection_count = sum((Counter(a) & Counter(b)).values())
        total_b = len(b)
        percentage_correct = (intersection_count / total_b * 100) if total_b > 0 else 0.0

        # Identify errors
        missing_connections = list(set(b) - set(a))
        hallucinations = [x for x in a if x not in c]
        revisited = [x for x in a if x in visited_nodes]

        # Collect all errors for this node
        errors = []
        if not a:
            errors.append("empty_connections")
        if missing_connections:
            errors.append("missing_connections")
        if hallucinations:
            errors.append("hallucination")
        if revisited:
            errors.append("revisited")
        if Counter(a) == Counter(b):
            errors.append("exact_match")

        eval_path[node] = {
            "belief_actions": a,
            "true_actions": b,
            "number_available_actions": total_b,
            "number_actions_correct": intersection_count,
            "percentage_correct": percentage_correct,
            "missing_connections": missing_connections,
            "hallucinations": hallucinations,
            "revisited": revisited,
            "errors": errors
        }

        visited_nodes.add(node)

    return eval_path
