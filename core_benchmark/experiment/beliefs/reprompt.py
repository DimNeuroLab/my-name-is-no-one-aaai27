import os
import ast
from typing import Type
import dspy
import pandas as pd
from tqdm.auto import tqdm

from experiment.agent.agent import Agent
from experiment.task.task import Task
from experiment.beliefs.reprompt_signatures import (
    BaseRepromptSignature,
    NextMoveSignature,
    make_SolvableFromNodeSignature,
    make_NextMoveSignature,
    DeadEndSignature,
    make_ValidMoveSignature
)
from experiment.utils.parsing import parse_path
from experiment.agent.planning_strategies import PredictStrategy, CoTStrategy
from experiment.experiment_utils import VariationConfig, ModelParams
from experiment.experiment_utils import GraphNaming, GraphDescriptionOrder, OutputFormat


def get_output_field_and_response(signature_class: Type[dspy.Signature], response: dspy.Signature = None):
    
    field_name = next(iter(signature_class.output_fields.keys()))
    # print(next(iter(signature_class.output_fields.values())))

    if response is None:
        return field_name, None
    else:
        return field_name, getattr(response, field_name)

def reprompt(var_config: VariationConfig,
             trialID: str,
             path: list,
             signature_class: BaseRepromptSignature) -> tuple[str, object]:

    agent = Agent(model_params=var_config.model, strategy=var_config.strategy)
    dspy.configure(lm=agent._lm)

    task: Task = Task(trialID=trialID, task_desc_id=0, map_dir=var_config.input_map_dir)

    predictor = dspy.Predict(signature_class)
    response = predictor(
        task=task.task_description,
        graph=task.graph_description,
        current_path=str(path),
    )

    response_name, response_content = get_output_field_and_response(signature_class, response)

    return (response_name, response_content)


def reprompt_deadends(var_config: VariationConfig, start: int | None = None, end: int | None = None):

    save_path = os.path.join(os.path.dirname(var_config.output_file), f"reprompted_deadends_{os.path.basename(var_config.output_file)}")

    analysis_df = pd.read_csv(var_config.output_file)

    expected_columns = [
        "TrialID",
        "task_completed_successfully",
        "original_path",
        "valid_path_segment",
        "path_until_mistake",
        "error_details",
        "label"
    ]
    df = analysis_df.copy()[expected_columns]
    df = df[df["label"] == "mistake-deadend-error"]
    if start is not None and end is not None:
        df = df.iloc[start:end]


    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        trial_id = row["TrialID"]
        path_until_error = parse_path(row["valid_path_segment"]) or []

        game = Task(trialID=trial_id, task_desc_id=0, map_dir=var_config.input_map_dir).game
        next_info = game.analyze_next_moves(path_until_error)
        available_moves = next_info.get("available_moves")

        # Dead-end check 5x
        recognize_deadend_list = []
        for _ in range(5):
            _, v = reprompt(var_config, trial_id, path_until_error, DeadEndSignature)
            recognize_deadend_list.append(v)


        rec = {
            "TrialID": trial_id,
            "label": row["label"],
            "available_moves": available_moves,
            "recognize_deadend_list": recognize_deadend_list,
            "deadend_majority": sorted(pd.Series(recognize_deadend_list).mode())[0]
        }
        results.append(rec)


    pd.DataFrame(results).to_csv(save_path, index=False)
    print(f"Saved reprompted deadend errors to {save_path}")



# only includes failed trials
def reprompt_errors(var_config: VariationConfig, start: int | None = None, end: int | None = None):

    save_path = os.path.join(os.path.dirname(var_config.output_file), f"reprompted_errors_{os.path.basename(var_config.output_file)}")

    analysis_df = pd.read_csv(var_config.output_file)

    expected_columns = [
        "TrialID",
        "task_completed_successfully",
        "original_path",
        "valid_path_segment",
        "path_until_mistake",
        "error_details",
        "label"
    ]
    df = analysis_df.copy()[expected_columns]
    df = df[(df["label"] == "mistake-error") | (df["label"] == "error")]
    if start is not None and end is not None:
        df = df.iloc[start:end]


    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        trial_id = row["TrialID"]
        valid_path_segment = parse_path(row["valid_path_segment"]) or []

        game = Task(trialID=trial_id, task_desc_id=0, map_dir=var_config.input_map_dir).game

        next_move_info = game.analyze_next_moves(valid_path_segment)
        valid_next_moves = next_move_info["available_moves"]
            
        next_moves = []
        next_move_valid_truth = []

        for _ in range(5):
            _, next_move = reprompt(var_config, row["TrialID"], valid_path_segment, NextMoveSignature)
            next_moves.append(next_move)
            next_move_valid_truth.append(next_move in valid_next_moves)

        next_move_valid_pred = []
        for next_move in next_moves:
            solvable_with_next_move_signature = make_ValidMoveSignature(next_move)
            _, is_valid = reprompt( var_config, row["TrialID"], valid_path_segment, solvable_with_next_move_signature)
            next_move_valid_pred.append(is_valid)
    
        reprompt_result = {
                            "TrialID": row["TrialID"],
                            "next_moves": next_moves,
                            "most_common_next_move": sorted(pd.Series(next_moves).mode())[0],
                            "next_move_valid_truth": next_move_valid_truth,
                            "next_move_valid_pred": next_move_valid_pred,
                            "most_common_next_move_valid_pred": sorted(pd.Series(next_move_valid_pred).mode())[0],
                            "is_move_valid_pred_correct": [x == y for x, y in zip(next_move_valid_truth, next_move_valid_pred)],
                            "average_is_move_valid_pred_correct": pd.Series([x == y for x, y in zip(next_move_valid_truth, next_move_valid_pred)]).mode()[0]
                        }

        results.append(reprompt_result)


    pd.DataFrame(results).to_csv(save_path, index=False)



def reprompt_mistakes(var_config: VariationConfig, start: int | None = None, end: int | None = None):

    save_path = os.path.join(os.path.dirname(var_config.output_file), f"reprompted_mistakes_{os.path.basename(var_config.output_file)}")

    analysis_df = pd.read_csv(var_config.output_file)

    expected_columns = [
        "TrialID",
        "task_completed_successfully",
        "original_path",
        "valid_path_segment",
        "path_until_mistake",
        "error_details",
        "label"
    ]
    df = analysis_df.copy()[expected_columns]
    df = df[(df["label"] == "mistake-error") | (df["label"] == "mistake-deadend-error")]
    if start is not None and end is not None:
        df = df.iloc[start:end]


    results = []
    

    for _, row in tqdm(df.iterrows(), total=len(df)):
        trial_id = row["TrialID"]
        path_until_mistake = parse_path(row["path_until_mistake"])

        game = Task(trialID=trial_id, task_desc_id=0, map_dir=var_config.input_map_dir).game

        next_move_info = game.analyze_next_moves(path_until_mistake)
        valid_next_moves = next_move_info["available_moves"]
        solvable_from_next_moves = next_move_info["solvable_from_next_moves"]


        next_move_signature = make_NextMoveSignature(valid_next_moves)
        is_solvable_truth = []
        next_moves = []
        for _ in range(5):
            _, next_move = reprompt(var_config, row["TrialID"], path_until_mistake, next_move_signature)
            next_moves.append(next_move)
            if next_move in valid_next_moves:
                is_solvable_truth.append(solvable_from_next_moves[next_move])
            else:
                is_solvable_truth.append(False)

        is_solvable_pred = []
        for next_move in next_moves:
            solvable_with_next_move_signature = make_SolvableFromNodeSignature(next_move)
            _, is_solvable = reprompt(var_config, row["TrialID"], path_until_mistake, solvable_with_next_move_signature)
            is_solvable_pred.append(is_solvable)


        reprompt_result = {
                            "TrialID": row["TrialID"],
                            "next_moves": next_moves,
                            "most_common_next_move": sorted(pd.Series(next_moves).mode())[0],
                            "is_solvable_truth": is_solvable_truth,
                            "is_solvable_pred": is_solvable_pred,
                            "most_common_is_solvable": sorted(pd.Series(is_solvable_pred).mode())[0],
                            "is_solvable_pred_correct": [x == y for x, y in zip(is_solvable_truth, is_solvable_pred)],
                            "average_is_solvable_pred_correct": pd.Series([x == y for x, y in zip(is_solvable_truth, is_solvable_pred)]).mode()[0]

                        }
        reprompt_result.update(next_move_info)

        results.append(reprompt_result)

    pd.DataFrame(results).to_csv(save_path, index=False)




if __name__ == "__main__":

    var_cfg = VariationConfig(
        model=ModelParams(model="gpt-4o-mini", api_key=os.environ.get("OPENAI_API_KEY"), temperature=0.5),
        strategy=PredictStrategy,
        graph_naming=GraphNaming.ORIGINAL,
        graph_desc_order=GraphDescriptionOrder.RANDOM_NODES_RANDOM_EDGES,
        output_format=OutputFormat.IDS,
        trial_ids=[],
        task_desc_ids=[0],
        output_file="outputs/gpt-4o-mini/PredictStrategy/original/random_nodes_random_edges/ids/path_analysis_rep.csv"
    )

    reprompt_mistakes(
        var_cfg,
        start=0,
        end=None
    )