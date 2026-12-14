from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit an existing semantic-ambiguity run for source and lexical leakage.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metadata_path = args.run_dir / "run_metadata.json"
    contexts_path = args.run_dir / "contexts.csv"
    classification_path = args.run_dir / "set_classification.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    sections = ["# Semantic ambiguity run diagnosis", ""]
    sections.append(f"- Recorded source: `{metadata.get('source', 'unknown')}`")
    sections.append(f"- Backend: `{metadata.get('backend', 'unknown')}`")
    sections.append(f"- Recorded contexts: `{metadata.get('n_contexts', 'unknown')}`")
    sections.append(f"- Recorded items: `{metadata.get('n_items', 'unknown')}`")

    if contexts_path.exists():
        contexts = pd.read_csv(contexts_path)
        sections.extend(["", "## Context inventory", ""])
        inventory = contexts.groupby([c for c in ("source", "domain", "set") if c in contexts], dropna=False).size()
        sections.append("```text")
        sections.append(inventory.to_string())
        sections.append("```")
        if "masked_all" in contexts:
            sections.append(f"Distinct fully masked sentences: **{contexts['masked_all'].nunique()}**")
        if set(contexts.get("source", pd.Series(dtype=str)).dropna().unique()) == {"matched_graph_description"}:
            sections.append(
                "This run contains only synthetic matched graph descriptions, not model reasoning or generic-language contexts."
            )

    if classification_path.exists():
        classification = pd.read_csv(classification_path)
        means = classification[classification["fold"].astype(str) == "mean"]
        sections.extend(["", "## Classification leakage", "", "```text"])
        columns = [c for c in ("representation", "protocol", "balanced_accuracy", "macro_f1") if c in means]
        sections.append(means[columns].to_string(index=False))
        sections.append("```")
        scores = means.set_index("representation")["balanced_accuracy"].to_dict() if "representation" in means else {}
        if scores:
            sections.append(
                "The unmasked score includes the focal label; target masking may still expose neighbouring labels; "
                "the fully masked score is the structural baseline."
            )

    output = args.output or args.run_dir / "diagnosis.md"
    output.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
