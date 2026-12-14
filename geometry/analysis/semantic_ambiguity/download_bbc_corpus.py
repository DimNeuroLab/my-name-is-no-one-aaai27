from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/bbc-text.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the lightweight BBC News topic corpus without extra packages."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/generic/bbc-text.csv"),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        print(f"Already exists: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, temporary)
    with temporary.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "text" not in (reader.fieldnames or []):
            temporary.unlink(missing_ok=True)
            raise ValueError("Downloaded CSV does not contain the expected 'text' column.")
        count = sum(1 for _ in reader)
    temporary.replace(args.output)
    print(f"Saved {count:,} articles to {args.output}")


if __name__ == "__main__":
    main()
