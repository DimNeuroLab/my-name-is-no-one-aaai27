import os
import sys
import json
import random
import pandas as pd
from tqdm.auto import tqdm
from experiment.task.thinkahead_maps.map import Map

# Ensure project root is on path when running directly
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from experiment.task.task import Task

from experiment.task.analysis.analysis_runner import run_analysis
from experiment.task.game.thinkahead_game import PlayThinkAhead
from experiment.experiment_utils import ExperimentVariation, GraphNaming, OutputFormat, Model


class RandomAgent:
    def __init__(self, game: PlayThinkAhead):
        self.game = game

    def play(self):
        while True:
            current_node = self.game.current_node
            neighbors = list(self.game._graph.neighbors(current_node))
            
            valid_moves = [node for node in neighbors if node not in self.game.path]
            
            if not valid_moves:
                break
            
            next_node = random.choice(valid_moves)
            self.game.visit_node(next_node)

        return self.game.path

MODEL = "random_agent"
STRATEGY = "random"

def run_random_agent(runs_per_trial = 500):
    
    with open("experiment/task/thinkahead_maps/maps_main_exp.txt", "r") as f:
        trialIDs = f.read().split()

    # Where to save results to integrate with path analysis
    results_dir = os.path.join("results", MODEL, STRATEGY)
    os.makedirs(results_dir, exist_ok=True)

    # Run the random agent for each map and collect rows compatible with run_path_analysis
    all_results_rows = []
    for trialID in tqdm(trialIDs, total=len(trialIDs), desc="Maps"):

        map_path = os.path.join("experiment/task/thinkahead_maps/exp_maps",GraphNaming.ORIGINAL_NAMING, f"{trialID}.json")
        with open(map_path, "r", encoding="utf-8") as f:
                raw_map_data = json.load(f)
        map = Map.from_json(raw_map_data)
        game = PlayThinkAhead(map)

        for run in range(runs_per_trial):
            game.reset_to_start()
            agent = RandomAgent(game)
            path_taken = agent.play()

            # Append a row matching the schema expected by run_path_analysis
            all_results_rows.append({
                "path": str(path_taken),
                "trialID": trialID,
                "model": MODEL,
                "strategy": STRATEGY,
                "task_desc_id": 0,  # Random agent does not use task descriptions
                "run": run,
                "grid_size": trialID[:4],
            })

    # Save a results CSV compatible with run_path_analysis
    results_file = os.path.join(results_dir, "results.csv")
    df_results = pd.DataFrame(all_results_rows)
    df_results.to_csv(results_file, index=False)
    print(f"[INFO] Saved RandomAgent runs to {results_file}")


if __name__ == "__main__":
    run_random_agent()

    var = ExperimentVariation(
        model = MODEL,
        graph_naming = GraphNaming.ORIGINAL_NAMING,
        results_path = "results/random_agent/random/results.csv"
    )

    run_analysis(var)
import os
import sys
import json
import random
import pandas as pd
from tqdm.auto import tqdm
from experiment.task.thinkahead_maps.map import Map

# Ensure project root is on path when running directly
if __name__ == "__main__":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from experiment.task.task import Task

from experiment.task.analysis.analysis_runner import run_analysis
from experiment.task.game.thinkahead_game import PlayThinkAhead
from experiment.experiment_utils import ExperimentVariation, GraphNaming, OutputFormat, Model


class RandomAgent:
    def __init__(self, game: PlayThinkAhead):
        self.game = game

    def play(self):
        while True:
            current_node = self.game.current_node
            neighbors = list(self.game._graph.neighbors(current_node))
            
            valid_moves = [node for node in neighbors if node not in self.game.path]
            
            if not valid_moves:
                break
            
            next_node = random.choice(valid_moves)
            self.game.visit_node(next_node)

        return self.game.path

MODEL = "random_agent"
STRATEGY = "random"

def run_random_agent(runs_per_trial = 5000):
    
    with open("experiment/task/thinkahead_maps/maps_main_exp.txt", "r") as f:
        trialIDs = f.read().split()

    # Where to save results to integrate with path analysis
    results_dir = os.path.join("results", MODEL, STRATEGY)
    os.makedirs(results_dir, exist_ok=True)

    # Run the random agent for each map and collect rows compatible with run_path_analysis
    all_results_rows = []
    for trialID in tqdm(trialIDs, total=len(trialIDs), desc="Maps"):

        map_path = os.path.join("experiment/task/thinkahead_maps/exp_maps",GraphNaming.ORIGINAL_NAMING, f"{trialID}.json")
        with open(map_path, "r", encoding="utf-8") as f:
                raw_map_data = json.load(f)
        map = Map.from_json(raw_map_data)
        game = PlayThinkAhead(map)

        for run in range(runs_per_trial):
            game.reset_to_start()
            agent = RandomAgent(game)
            path_taken = agent.play()

            # Append a row matching the schema expected by run_path_analysis
            all_results_rows.append({
                "path": str(path_taken),
                "trialID": trialID,
                "model": MODEL,
                "strategy": STRATEGY,
                "task_desc_id": 0,  # Random agent does not use task descriptions
                "run": run,
                "grid_size": trialID[:4],
            })

    # Save a results CSV compatible with run_path_analysis
    results_file = os.path.join(results_dir, "results.csv")
    df_results = pd.DataFrame(all_results_rows)
    df_results.to_csv(results_file, index=False)
    print(f"[INFO] Saved RandomAgent runs to {results_file}")


if __name__ == "__main__":
    run_random_agent()

    var = ExperimentVariation(
        model = MODEL,
        graph_naming = GraphNaming.ORIGINAL_NAMING,
        results_path = "results/random_agent/random/results.csv"
    )

    run_analysis(var)
