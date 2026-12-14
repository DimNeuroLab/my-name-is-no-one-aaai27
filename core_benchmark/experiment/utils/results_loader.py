import glob
import os
import pandas as pd
from typing import List, Union

from experiment.experiment_utils import ExperimentVariation, ExperimentVariations

def _resolve_path(path: str) -> str | None:
    """Return path if it exists, otherwise the most recent timestamped variant."""
    if path and os.path.exists(path):
        return path
    # Fall back to the most recent timestamped file in the same directory.
    # e.g. path_analysis_results.csv → path_analysis_results_*.csv
    stem, ext = os.path.splitext(path)
    candidates = glob.glob(f"{stem}_*{ext}")
    return max(candidates) if candidates else None

def load_analysis(exp_var: Union[List[ExperimentVariation], ExperimentVariations]) -> pd.DataFrame:
    """
    Load all CSVs from a list of ExperimentVariation objects or an ExperimentVariations container,
    tag each row with the variation-defining parameters, and concatenate them into a single DataFrame.
    """
    # Get the list of ExperimentVariation objects
    if isinstance(exp_var, ExperimentVariations):
        variations = exp_var.get_variations()
    elif isinstance(exp_var, list) and all(isinstance(v, ExperimentVariation) for v in exp_var):
        variations = exp_var
    else:
        raise ValueError("Input must be a list of ExperimentVariation or an ExperimentVariations object.")

    dfs = []
    for var in variations:

        path = _resolve_path(var.analysis_path)
        if not path:
            print(f"Warning: analysis_path does not exist for {var.model} {var.strategy.__name__}")
            continue

        df = pd.read_csv(path)
        # Tag each row with variation metadata
        df = df.assign(
            model=str(var.model.value),
            strategy=var.strategy.__name__,
            graph_naming=var.graph_naming.value,
            graph_desc_order=var.graph_description_order.value,
            output_format=var.output_format.value,
            task_desc_id=var.task_desc_id.value
        )
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
