import os
import pandas as pd
from tqdm.auto import tqdm

from collections import defaultdict, Counter

from experiment.task.thinkahead_maps.map import Map

from experiment.utils.parsing import parse_path, parse_dict

from experiment.task.task import Task

from collections import Counter 





def maximum_likelihood_path(paths):
    END = 100  # special token for path termination
    history = []
    remaining_paths = paths.copy()
    
    while True:
        # Collect next nodes or END if path terminates
        next_nodes = []
        for path in remaining_paths:
            if len(path) > len(history) and path[:len(history)] == history:
                next_nodes.append(path[len(history)])
            elif len(path) == len(history) and path[:len(history)] == history:
                next_nodes.append(END)
        
        if not next_nodes:
            break  # no paths extend history
        
        counts = Counter(next_nodes)
        max_count = max(counts.values())
        
        # Nodes with maximum count
        candidates = sorted([n for n, c in counts.items() if c == max_count])
        
        # Pick the first candidate (deterministic)
        next_node = candidates[0]
        
        if next_node == END:
            break  # stop path here
        
        # Extend consensus path
        history.append(next_node)
        
        # Keep only paths compatible with new history
        remaining_paths = [
            p for p in remaining_paths
            if len(p) >= len(history) and p[:len(history)] == history
        ]
    
    return history




def make_belief_df(model: str = "gpt-4o-mini", strategy: str = "PredictStrategy", game_results_file: str = "game_results.csv"):

    dir = os.path.join("outputs", model, strategy)
    df = pd.read_csv(os.path.join(dir, game_results_file))
    
    df_list = []
    for trialID in tqdm(df["TrialID"].unique(), total =len(df["TrialID"].unique()), desc="Trials"):

        df_trial = df[df["TrialID"] == trialID]

        paths = df_trial["original_path"].apply(parse_path).tolist()

        game = Task(trialID).game

        result = maximum_likelihood_path(paths)

        metrics = game.analyze_path(result)

        metrics.update({
            "TrialID": trialID,
            "consensus_path": result
        })

        df_list.append(metrics)

        df_results = pd.DataFrame(df_list)
        df_results.to_csv(os.path.join(dir, "analysis_consensus_paths.csv"), index=False)


if __name__ == "__main__":
    make_belief_df(game_results_file = "path_analysis_temp_1.csv")