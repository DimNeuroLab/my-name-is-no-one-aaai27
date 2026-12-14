#!/usr/bin/env python3
"""Does the embedding template change anything that matters?

Every feature in this analysis is z-scored, and the null is a permutation of
the same labels. A template that raises all cosine similarities uniformly is
therefore invisible: standardisation removes the shift and the shuffled null
shifts with it. The only thing a template can change that survives is the
*relative ordering* of pairwise similarities — whether the closest pair of
names is still the closest pair once both are wrapped in scaffolding.

So compare templates by rank agreement across the full pairwise similarity
matrix, not by mean similarity. If Spearman rho is ~0.95+, template choice is
irrelevant and one run suffices. If it is low, the choice is a real research
decision and the faithful-to-prompt options should win.

Cost: one embedding call per template over the 48-label pool.

    python template_check.py --results PATH/TO/results --backend openai
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy import stats as sps

from labelgeom.embed import DEFAULT_MODELS, embed_labels, is_fake
from labelgeom.extract import load_graph_views

TEMPLATES = {
    "bare": "{label}",
    "node": "Node {label}",
    "path": "the path visits {label}",
    "called": "a node called {label}",
}


def pairwise(labels, embeddings) -> np.ndarray:
    matrix = np.vstack([embeddings[label] for label in labels])
    similarity = matrix @ matrix.T
    return similarity[np.triu_indices(len(labels), k=1)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--naming", default="names_naming",
                        choices=["names_naming", "random_naming"])
    parser.add_argument("--outdir", type=Path, default=Path("out"))
    args = parser.parse_args(argv)

    views = load_graph_views(args.results / "call_manifest.jsonl")
    labels = sorted({
        label for key, view in views.items()
        if key[1] == args.naming for label in view.labels
    })
    print(f"{len(labels)} labels, {len(labels) * (len(labels) - 1) // 2} pairs\n")

    vectors = {}
    for name, template in TEMPLATES.items():
        vectors[name] = pairwise(labels, embed_labels(
            labels,
            backend=args.backend,
            model=args.model,
            cache_path=args.outdir / "embedding_cache.json",
            template=template,
        ))
        print(f"  {name:7s} {template!r:28s} "
              f"mean cos {vectors[name].mean():.3f}  sd {vectors[name].std():.3f}")

    print("\nRank agreement between templates (Spearman rho over all pairs):\n")
    names = list(TEMPLATES)
    print("         " + "".join(f"{n:>9s}" for n in names))
    worst = 1.0
    for a in names:
        row = f"{a:>8s} "
        for b in names:
            rho = 1.0 if a == b else float(sps.spearmanr(vectors[a], vectors[b]).statistic)
            worst = min(worst, rho)
            row += f"{rho:9.3f}"
        print(row)

    print()
    if is_fake(args.backend):
        print("Backend 'hash' has no semantics; templates are unrelated by construction.")
    elif worst >= 0.95:
        print(f"Lowest rho {worst:.3f}. Template choice does not change the ordering, "
              "so it cannot change the analysis. One run is enough.")
    elif worst >= 0.80:
        print(f"Lowest rho {worst:.3f}. Mostly stable. Rerun with 'node' as a check.")
    else:
        print(f"Lowest rho {worst:.3f}. Template materially changes which labels count "
              "as confusable, so it is a real research choice. Prefer templates that "
              "match the prompt text: 'bare' and 'node'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
