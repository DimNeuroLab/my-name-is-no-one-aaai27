import dspy
import json
import os
import pandas as pd
from tqdm import tqdm
from typing import Dict, Any, Optional, List
from experiment.agent.planning_strategies import CoTStrategy
from experiment.agent.results_class import Results
from experiment.experiment_utils import ExperimentVariation, ModelConfig
from experiment.experiment_configs import Model
from experiment.task.task import Task
from experiment.experiment_configs import TaskDescriptionID, GraphNaming, GraphDescriptionOrder


class CoTAnalysisSignature(dspy.Signature):
    """
    Analyze chain-of-thought reasoning for graph-based planning behavior.

    RULES:
    - Count only what is explicitly stated.
    - A path simulation is a forward attempt.
    - A backtrack is the decision to stop that attempt.
    """

    reasoning: str = dspy.InputField(
        desc="Chain-of-thought reasoning text describing path planning in a graph."
    )

    num_path_simulations: int = dspy.OutputField(
        desc=(
            "Number of forward path attempts made by the model. "
            "Count a path simulation whenever the model starts following a specific "
            "sequence of nodes (e.g., 'A → B → C'), regardless of whether it later "
            "succeeds or fails."
        )
    )

    num_backtrack_events: int = dspy.OutputField(
        desc=(
            "Number of times the model explicitly stops or abandons a path simulation. "
            "Count a backtrack whenever the model states that a current path will not "
            "be continued and switches to a different path. "
            "How far the model goes back does NOT matter."
        )
    )

    max_lookahead_depth: int = dspy.OutputField(
        desc=(
            "Maximum number of future steps the model plans ahead at once. "
            "Count the largest number of node transitions mentioned together as a plan."
        )
    )

    path_lengths: list[int] = dspy.OutputField(
        desc=(
            "Length of each path simulation, measured as the number of nodes in that "
            "path before it ends (either by backtracking or by reaching a solution). "
            "Each value must correspond to one path simulation."
        )
    )

    unique_nodes_mentioned: int = dspy.OutputField(
        desc=(
            "Number of distinct graph nodes mentioned anywhere in the reasoning."
        )
    )

    surrender_detected: bool = dspy.OutputField(
        desc=(
            "Whether the model explicitly gave up and consciously provided an imperfect solution. "
            "Look for phrases like 'it is not possible to visit all Reward Nodes', "
            "'the best we can do is', 'visits the most Reward Nodes', "
            "or similar admissions of providing a suboptimal solution."
        )
    )

    confidence_claimed: bool = dspy.OutputField(
        desc=(
            "Whether the model explicitly claimed to have found the optimal solution. "
            "Look for phrases like 'visits all Reward Nodes exactly once', "
            "'this path is valid', 'follows all rules', "
            "or similar confidence claims about finding a complete solution."
        )
    )



def configure_analysis_model(model_config: Optional[ModelConfig] = None) -> None:
    """
    Configure DSPy model for CoT analysis.
    
    Args:
        model_config: ModelConfig object. If None, uses default GPT-4o-mini config
    """
    if model_config is None:
        # Default config for analysis
        model_config = ModelConfig(
            model=Model.GPT4o,
            api_key=os.environ.get("OPENAI_API_KEY"),
            max_tokens=2000,
            temperature=0.1
        )
    
    # Configure DSPy with the model
    lm = dspy.LM(**model_config.to_kwargs())
    dspy.configure(lm=lm)



def analyze_cot_batch(exp_var: ExperimentVariation, analysis_model_config: Optional[ModelConfig] = None) -> pd.DataFrame:
    """
    Analyze Chain of Thought reasoning from a CSV file of results.
    """

    assert exp_var.strategy == CoTStrategy, "Config must be CotStrategy"
    
    # Configure the analysis model
    configure_analysis_model(analysis_model_config)

    # Use ExperimentVariation fields
    results_csv_path = exp_var.results_path
    model_name = exp_var.model.model if hasattr(exp_var.model, 'model') else exp_var.model
    task_desc_id = exp_var.task_desc_id
    # Use exp_var.graph_naming and exp_var.graph_description_order directly below

    # Load results from CSV
    df = pd.read_csv(results_csv_path)

    # Initialize DSPy predict module
    cot_analyzer = dspy.Predict(CoTAnalysisSignature)

    analysis_results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Analyzing CoT"):
        try:
            # Parse path from string to list
            path_str = row['path'].strip('[]')
            path = [int(x.strip()) for x in path_str.split(',')]

            # Create Results object
            result = Results(path=path, reasoning=row['reasoning'])

            # Get trial metadata
            trial_id = row['trialID']
            task = Task(
                trialID=trial_id,
                task_desc_id=task_desc_id,
                graph_naming=exp_var.graph_naming,
                graph_description_order=exp_var.graph_description_order
            )

            # Analyze the reasoning
            analysis = cot_analyzer(reasoning=result.reasoning)

            # Prepare results with metadata
            analysis_row = {
                # Trial metadata
                'trialID': trial_id,
                'task_desc_id': task_desc_id,
                'grid_size': task.map.size,
                'depth_id': task.map.depth_id,
                'model': model_name,
                'graph_naming': exp_var.graph_naming,
                'graph_description_order': exp_var.graph_description_order,

                # CoT analysis metrics (REDUCED SET)
                'num_path_simulations': analysis.num_path_simulations,
                'num_backtrack_events': analysis.num_backtrack_events,
                'max_lookahead_depth': analysis.max_lookahead_depth,
                'path_lengths': analysis.path_lengths,
                'unique_nodes_mentioned': analysis.unique_nodes_mentioned,
                'surrender_detected': analysis.surrender_detected,
                'confidence_claimed': analysis.confidence_claimed,

                # Original data
                'original_path': path,
                'original_reasoning': result.reasoning,
                'analysis_successful': True
            }

        except Exception as e:
            print(f"Error analyzing row {idx}: {e}")

            # Try to recover metadata
            trial_id = row.get('trialID', f'unknown_{idx}')
            try:
                task = Task(
                    trialID=trial_id,
                    task_desc_id=task_desc_id,
                    graph_naming=exp_var.graph_naming,
                    graph_description_order=exp_var.graph_description_order
                )
                grid_size = task.map.size
                depth_id = task.map.depth_id
            except Exception:
                grid_size = None
                depth_id = None

            analysis_row = {
                'trialID': trial_id,
                'task_desc_id': task_desc_id,
                'grid_size': grid_size,
                'depth_id': depth_id,
                'model': model_name,
                'graph_naming': exp_var.graph_naming,
                'graph_description_order': exp_var.graph_description_order,

                # CoT analysis metrics (set to None on failure)
                'num_path_simulations': None,
                'num_backtrack_events': None,
                'max_lookahead_depth': None,
                'path_lengths': None,
                'unique_nodes_mentioned': None,
                'surrender_detected': None,
                'confidence_claimed': None,

                'analysis_summary': f"Analysis failed: {str(e)}",
                'original_path': None,
                'original_reasoning': row.get('reasoning', ''),
                'analysis_successful': False
            }

        analysis_results.append(analysis_row)

    # Create DataFrame
    results_df = pd.DataFrame(analysis_results)

    # Save to CSV
    results_dir = os.path.dirname(results_csv_path)
    output_file = os.path.join(results_dir, "cot_analysis.csv")
    results_df.to_csv(output_file, index=False)
    print(f"Saved CoT analysis to {output_file}")