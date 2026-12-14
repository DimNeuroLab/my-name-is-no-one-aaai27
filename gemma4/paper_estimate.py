"""Gemma 4 relabeling estimate as printed in the paper and supplement.

Mean over the 13 model/mode conditions of (Names - Numeric) reward, using task
wordings 0 and 1 (the wordings run for every condition), with a 95% graph
bootstrap: the 90 graphs are resampled with replacement, conditions are fixed,
10,000 resamples, Python `random.Random(0)`.

Within a condition, reward is pooled over all responses on the resampled graphs
(a graph drawn twice counts twice).

Usage:
    python3 paper_estimate.py [data/runs.csv]
"""
import collections
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDINGS = ("0", "1")
B = 10_000


def load(path):
    sums = collections.defaultdict(float)
    counts = collections.defaultdict(int)
    conditions, graphs = set(), set()
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["prompt"] not in WORDINGS:
                continue
            key = (r["size"], r["mode"], r["naming"], r["TrialID"])
            sums[key] += float(r["reward"])
            counts[key] += 1
            conditions.add((r["size"], r["mode"]))
            graphs.add(r["TrialID"])
    return sums, counts, sorted(conditions), sorted(graphs)


def estimate(sums, counts, conditions, sample, names):
    deltas = []
    for size, mode in conditions:
        means = []
        for naming in ("Numeric", names):
            s = sum(sums[(size, mode, naming, g)] for g in sample)
            n = sum(counts[(size, mode, naming, g)] for g in sample)
            means.append(s / n)
        deltas.append(means[1] - means[0])
    return sum(deltas) / len(deltas), deltas


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else HERE / "data" / "runs.csv"
    sums, counts, conditions, graphs = load(path)
    for names, label in (("NamesNumOrder", "Names in the numbers' order"),
                         ("Names", "Names, alphabetical")):
        mean, deltas = estimate(sums, counts, conditions, graphs, names)
        line = (f"{label}: conditions={len(conditions)} graphs={len(graphs)} "
                f"mean={mean:.2f} negative={sum(d < 0 for d in deltas)}/{len(deltas)}")
        if names == "NamesNumOrder":
            rng = random.Random(0)
            boot = sorted(
                estimate(sums, counts, conditions,
                         [rng.choice(graphs) for _ in graphs], names)[0]
                for _ in range(B))
            line += f" ci95=[{boot[int(.025 * B)]:.2f}, {boot[int(.975 * B) - 1]:.2f}]"
        print(line, flush=True)


if __name__ == "__main__":
    main()
