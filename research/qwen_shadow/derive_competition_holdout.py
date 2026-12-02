"""Derive state-level E01 diagnostics excluded from a conservative train set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .build_competition_dagger_data import _balanced_select, _rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broad-data-root", type=Path, required=True)
    parser.add_argument("--train-data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    train_hashes = {
        str(row["source_state_sha256"])
        for row in _rows(args.train_data_root / "train.jsonl")
        if str(row.get("group_id", "")).startswith("competition:")
    }
    candidates = [
        row
        for row in _rows(args.broad_data_root / "train.jsonl")
        if str(row.get("group_id", "")).startswith("competition:")
        and not bool(row.get("mirrored"))
        and str(row["source_state_sha256"]) not in train_hashes
    ]
    selected = _balanced_select(candidates, args.maximum, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in selected:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    print(
        json.dumps(
            {
                "candidates": len(candidates),
                "selected": len(selected),
                "train_hashes": len(train_hashes),
            }
        )
    )


if __name__ == "__main__":
    main()
