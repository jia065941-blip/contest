from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--examples", type=int, default=8)
    args = parser.parse_args()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for result_path in args.results:
        with result_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["qwen_action"] == row["knowledge_action"]:
                    continue
                if float(row["confidence_margin"]) < args.min_confidence:
                    continue
                key = (
                    tuple(row["knowledge_reasons"]),
                    int(row["entity_type"]),
                    bool(row["terminal_mode"]),
                    int(row["knowledge_action"]),
                    int(row["qwen_action"]),
                )
                groups[key].append(row)
    proposals = []
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    for index, (key, rows) in enumerate(ordered, 1):
        reasons, entity_type, terminal, old_action, proposed_action = key
        proposals.append(
            {
                "candidate_id": f"QRC-{index:04d}",
                "status": "proposal_only",
                "trigger_cluster": {
                    "active_rules": list(reasons),
                    "entity_type": entity_type,
                    "terminal_mode": terminal,
                },
                "current_rule_action": old_action,
                "proposed_action": proposed_action,
                "support": len(rows),
                "mean_confidence_margin": statistics.fmean(
                    float(row["confidence_margin"]) for row in rows
                ),
                "qwen_ppo_agreement": statistics.fmean(
                    float(row["qwen_ppo_agree"]) for row in rows
                ),
                "examples": [row["shadow_id"] for row in rows[: args.examples]],
                "admitted": False,
                "required_next_evidence": [
                    "same-state LEFT/STRAIGHT/RIGHT counterfactual returns",
                    "independent held-out map groups",
                    "left-right mirrored regression",
                    "no regression in frozen baseline suite"
                ]
            }
        )
    payload = {
        "schema_version": "rule-candidate-report-v1",
        "sources": [str(path) for path in args.results],
        "minimum_confidence_margin": args.min_confidence,
        "candidate_count": len(proposals),
        "automatic_admission": False,
        "candidates": proposals,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"candidate_count": len(proposals), "output": str(args.output)}))


if __name__ == "__main__":
    main()
