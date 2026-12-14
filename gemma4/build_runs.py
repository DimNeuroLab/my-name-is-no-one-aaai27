"""
Build the run table for the Gemma 4 replication from the stored, scored outputs.

Reads data/results/<model>/<Strategy>/<naming>/sorted_nodes_sorted_edges/ids/<prompt>/
(path_analysis_results_*.csv: scored paths; results_*.csv: finish reason and token counts).
Writes data/runs.csv with one row per model run. Calls no model.

Conventions (as in the paper):
- reward = % of reward nodes collected before the first invalid move;
- a run without a usable path (unparseable, or empty) counts as reward 0 and no success.

    python build_runs.py
"""
import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REWARD = "percentage_total_rewards_collected_in_valid_segment"
SUCCESS = "task_completed_successfully"

SIZES = {"google-gemma-4-e2b-it": "E2B", "google-gemma-4-e4b-it": "E4B", "google-gemma-4-12b-it": "12B",
         "google-gemma-4-26b-a4b-it": "26B MoE", "google-gemma-4-31b-it": "31B"}
NAMINGS = {"random_naming": "Numeric", "names_naming": "Names", "names_numeric_order_naming": "NamesNumOrder"}


def main():
    frames = []
    for d in sorted(glob.glob(str(DATA / "results/*/*Strategy/*_naming/sorted_nodes_sorted_edges/ids/*"))):
        parts = Path(d).parts
        folder, strat_dir, naming, prompt = parts[-6], parts[-5], parts[-4], parts[-1]
        thinking = folder.endswith("-think")
        model = folder[: -len("-think")] if thinking else folder
        files = glob.glob(f"{d}/path_analysis_results*.csv")
        assert len(files) == 1, d
        df = pd.read_csv(files[0])
        res = pd.read_csv(files[0].replace("path_analysis_", ""))
        res = res.set_index("trialID").reindex(df["TrialID"]).reset_index(drop=True)
        df["finish_reason"] = res["finish_reason"].values
        df["completion_tokens"] = res["completion_tokens"].values
        df = df.assign(size=SIZES[model], mode="Thinking" if thinking else strat_dir.replace("Strategy", ""),
                       naming=NAMINGS[naming], prompt=int(prompt))
        frames.append(df)
    runs = pd.concat(frames, ignore_index=True)
    runs["reward"] = pd.to_numeric(runs[REWARD], errors="coerce")
    runs["success"] = runs[SUCCESS].astype(str).str.lower().eq("true").astype(float)
    invalid = runs["invalid_path_format"].fillna(False).astype(bool)
    runs["no_path"] = invalid | runs["original_path"].astype(str).str.strip().isin(["[]", "", "nan"])
    runs.loc[runs["no_path"], ["reward", "success"]] = 0.0
    runs["reward"] = runs["reward"].fillna(0.0)
    runs["out_of_tokens"] = runs["finish_reason"].eq("length")
    cols = ["size", "mode", "naming", "prompt", "TrialID", "grid_size", "reward", "success", "no_path",
            "out_of_tokens", "completion_tokens"]
    runs = runs[cols].sort_values(cols[:5]).reset_index(drop=True)
    runs.to_csv(DATA / "runs.csv", index=False)
    print(len(runs), "runs")


if __name__ == "__main__":
    main()
