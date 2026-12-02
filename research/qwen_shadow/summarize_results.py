"""Aggregate completed per-map Qwen shadow result files."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    counts: Counter[str] = Counter()
    margins: list[float] = []
    maps: dict[str, Counter[str]] = {}
    profiles: set[str] = set()
    knowledge_hashes: set[str] = set()
    for path in args.results:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                map_name = Path(row["source"]).parent.name
                per_map = maps.setdefault(map_name, Counter())
                for target in (counts, per_map):
                    target["rows"] += 1
                    target["qwen_ppo_agree"] += int(row["qwen_ppo_agree"])
                    target["qwen_knowledge_agree"] += int(row["qwen_knowledge_agree"])
                    target[f"action_{row['qwen_action']}"] += 1
                margins.append(float(row["confidence_margin"]))
                profiles.add(row.get("prompt_profile", "unknown"))
                knowledge_hashes.add(row["knowledge_sha256"])
    if not counts["rows"]:
        raise ValueError("no result rows")
    if len(profiles) != 1 or len(knowledge_hashes) != 1:
        raise ValueError("mixed prompt profiles or knowledge hashes")

    def report(counter: Counter[str]) -> dict:
        total = counter["rows"]
        return {
            "rows": total,
            "qwen_ppo_agreement": counter["qwen_ppo_agree"] / total,
            "qwen_knowledge_agreement": counter["qwen_knowledge_agree"] / total,
            "qwen_action_counts": {
                str(action): counter[f"action_{action}"] for action in range(3)
            },
        }

    payload = {
        "schema_version": "qwen-shadow-aggregate-v1",
        "status": "complete",
        "source_results": [str(path.resolve()) for path in args.results],
        "overall": report(counts),
        "maps": {name: report(counter) for name, counter in sorted(maps.items())},
        "confidence_margin_mean": statistics.fmean(margins),
        "prompt_profile": next(iter(profiles)),
        "knowledge_sha256": next(iter(knowledge_hashes)),
        "limitations": [
            "agreement measures frozen-PPO imitation, not counterfactual superiority",
            "shadow scoring did not alter simulator actions or outcomes",
            "native full-simulation takeover remains required before promotion",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
