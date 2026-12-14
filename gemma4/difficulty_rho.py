"""Graph-difficulty correlation for Gemma 4 (supplement table "gemma-rho").

Spearman rho between a model's per-graph reward (averaged over all available prompt wordings) and the
mean human reward per graph (subject x graph means, averaged over the 31 participants). Uses
data/runs.csv (see build_runs.py) and core_benchmark/results/subjects/path_analysis_results.csv.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REWARD = "percentage_total_rewards_collected_in_valid_segment"
SIZES = ["E2B", "E4B", "12B", "26B MoE", "31B"]
MODES = ["Predict", "CoT", "Thinking"]


def human_profile():
    subj = pd.read_csv(ROOT / "core_benchmark/results/subjects/path_analysis_results.csv")
    subj[REWARD] = pd.to_numeric(subj[REWARD], errors="coerce")
    return subj.pivot_table(index="subjID", columns="TrialID", values=REWARD, aggfunc="mean").mean()


def main():
    human = human_profile()
    runs = pd.read_csv(HERE / "data/runs.csv")
    rows = []
    for (size, mode, naming), group in runs.groupby(["size", "mode", "naming"]):
        per_graph = group.groupby("TrialID")["reward"].mean().reindex(human.index)
        ok = per_graph.notna() & human.notna()
        rows.append(dict(size=size, mode=mode, naming=naming, prompts=group["prompt"].nunique(),
                         graphs=int(ok.sum()), rho=spearmanr(per_graph[ok], human[ok])[0]))
    table = pd.DataFrame(rows)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "difficulty_rho.csv", index=False)
    numeric = table[table["naming"] == "Numeric"].pivot(index="size", columns="mode", values="rho")
    print(numeric.reindex(index=[s for s in SIZES if s in numeric.index],
                          columns=[m for m in MODES if m in numeric.columns]).round(3).to_string())


if __name__ == "__main__":
    main()
