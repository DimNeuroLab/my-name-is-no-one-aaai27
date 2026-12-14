"""Luna label gaps under the shared neutral orders, rebuilt from answers.jsonl.

Reproduces the intervals reported in the supplement (Luna table) with the original estimators:
- answer only: whole-graph bootstrap of analyze_luna_none_visible_full.py (random.Random(2026110102),
  graphs in sorted order, 10,000 resamples, percentile indices 249 and 9749);
- private reasoning, low: luna_paired_estimands.analyze_scores (seed 20261028);
- visible CoT: deterministic full-design bounds, each missing response set to 0 or 1.
Offline; makes no model requests.
"""
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "fixed_neutral_order_1620_historical_prompt"), str(ROOT / "luna_analysis")]
import experiment as e  # noqa: E402
from luna_paired_estimands import analyze_scores  # noqa: E402

RUNS = {
    "answer_only": "luna_none_answer_only_1620_20261101",
    "visible_cot": "luna_none_visible_1620_20261101",
    "private_low": "luna_low_ordering_1620_20261031",
}
EXPECTED = {  # supplement, Luna table
    "answer_only": (2.30, -0.85, 5.51),
    "visible_cot": (None, -4.24, -1.65),
    "private_low": (-0.67, -2.99, 1.69),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def scores_for(folder):
    d = ROOT / folder
    graphs = {g["graph_id"]: g for g in json.loads((d / "graphs.json").read_text())}
    plan = {c["call_id"]: c for c in read_jsonl(d / "manifest.jsonl")}
    scores = {}
    for a in read_jsonl(d / "answers.jsonl"):
        if a["result"]["status"] != "received":
            continue
        c = plan[a["call_id"]]
        reward = e.score(a["text"], graphs[c["graph_id"]], c["label"])["reward"]
        scores[(c["graph_id"], c["policy"], c["label"], c["repeat"])] = reward
    return graphs, scores


def answer_only_bootstrap(graphs, scores):
    diffs = []
    for g in sorted(graphs):
        cell = {lab: [v for (gg, p, lab2, _), v in scores.items() if gg == g and lab2 == lab and p.startswith("neutral_")]
                for lab in ("names", "numeric")}
        diffs.append(statistics.mean(cell["names"]) - statistics.mean(cell["numeric"]))
    rng = random.Random(2026110102)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(10000))
    return 100 * statistics.mean(diffs), 100 * boot[249], 100 * boot[9749]


def full_design_bounds(graphs, scores):
    lower = upper = 0.0
    for g in graphs:
        bounds = {}
        for lab in ("numeric", "names"):
            keys = [(g, p, lab, r) for p in ("neutral_A", "neutral_B") for r in range(3)]
            known = sum(scores[k] for k in keys if k in scores)
            absent = sum(k not in scores for k in keys)
            bounds[lab] = (known / len(keys), (known + absent) / len(keys))
        lower += bounds["names"][0] - bounds["numeric"][1]
        upper += bounds["names"][1] - bounds["numeric"][0]
    return None, 100 * lower / len(graphs), 100 * upper / len(graphs)


def main():
    for arm, folder in RUNS.items():
        graphs, scores = scores_for(folder)
        if arm == "answer_only":
            got = answer_only_bootstrap(graphs, scores)
        elif arm == "visible_cot":
            got = full_design_bounds(graphs, scores)
        else:
            est = analyze_scores(scores, list(graphs), e.POLICIES, e.LABELS)["estimates"]["pooled_neutral"]
            got = (est["names_minus_numeric_pp"], *est["ci_pp"])
        shown = ", ".join("-" if v is None else f"{v:+.3f}" for v in got)
        print(f"{arm:12s} responses {len(scores):5d}  Names - Numeric (pp): {shown}")
        for g, x in zip(got, EXPECTED[arm]):
            assert (g is None) == (x is None) and (x is None or round(g, 2) == x), (arm, got, EXPECTED[arm])
    print("All three Luna rows match the supplement.")


if __name__ == "__main__":
    main()
