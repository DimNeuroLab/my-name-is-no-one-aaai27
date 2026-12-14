from __future__ import annotations

import argparse
import json
from pathlib import Path

from .datasets import DEFAULT_LABEL_SETS, DEFAULT_MAPS_ROOT, PROJECT_ROOT, load_label_sets


def relabel_map(data: dict, labels: list[str]) -> dict:
    node_ids = [int(node["ID"]) for node in data["nodes"]]
    if max(node_ids) >= len(labels):
        raise ValueError("Not enough place labels for this map.")
    lookup = {node_id: labels[node_id] for node_id in node_ids}
    result = dict(data)
    result["start"] = lookup[int(data["start"])]
    result["nodes"] = [{**node, "ID": lookup[int(node["ID"])]} for node in data["nodes"]]
    result["links"] = [
        {**edge, "SOURCE": lookup[int(edge["SOURCE"])], "TARGET": lookup[int(edge["TARGET"])]}
        for edge in data["links"]
    ]
    if data.get("optimal_path") is not None:
        result["optimal_path"] = [lookup[int(node)] for node in data["optimal_path"]]
    if data.get("optimal_node_mapping") is not None:
        result["optimal_node_mapping"] = {
            lookup[int(node)]: order for node, order in data["optimal_node_mapping"].items()
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the places_naming map condition.")
    parser.add_argument("--label-sets", type=Path, default=DEFAULT_LABEL_SETS)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_MAPS_ROOT / "original_naming")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MAPS_ROOT / "places_naming")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    labels = load_label_sets(args.label_sets)["places"]
    source_paths = sorted(args.source_dir.glob("*.json"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in source_paths:
        destination = args.output_dir / source.name
        if destination.exists() and not args.overwrite:
            continue
        data = json.loads(source.read_text(encoding="utf-8"))
        destination.write_text(json.dumps(relabel_map(data, labels), indent=2), encoding="utf-8")

    mapping_root = PROJECT_ROOT / "experiment" / "task" / "thinkahead_maps"
    (mapping_root / "place_to_node_id_mapping.json").write_text(
        json.dumps({label: index for index, label in enumerate(labels)}, indent=2), encoding="utf-8"
    )
    (mapping_root / "node_id_to_place_mapping.json").write_text(
        json.dumps({str(index): label for index, label in enumerate(labels)}, indent=2), encoding="utf-8"
    )
    print(f"Created {len(source_paths)} place-labelled maps in {args.output_dir}")


if __name__ == "__main__":
    main()
