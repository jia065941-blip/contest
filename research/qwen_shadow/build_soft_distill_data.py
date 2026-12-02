"""Build H=1 soft-policy-distillation data from PPO and DAgger states."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import numpy as np

from .counterfactual_data import mirror_observation
from .features import serialize_chunk_observation
from .knowledge import KnowledgeBase
from .ppo_teacher import FrozenPPOTeacher


SCHEMA_VERSION = "qwen-motion-soft-distill-data-v1"


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _dagger_rows(root: Path, map_name: str) -> Iterable[dict[str, Any]]:
    for path in sorted(root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                mask = [int(value) for value in row["action_mask"]]
                if len(row.get("observation", ())) == 85 and sum(mask) > 1:
                    yield {
                        "sample_id": hashlib.sha256(
                            f"dagger:{map_name}:{row['state_sha256']}".encode("ascii")
                        ).hexdigest(),
                        "split": "train",
                        "group_id": f"dagger:{map_name}",
                        "map": map_name,
                        "arm": "qwen_dagger",
                        "mirrored": False,
                        "source_state_sha256": row["state_sha256"],
                        "step": int(row["step"]),
                        "entity_id": int(row["entity_id"]),
                        "entity_type": int(row["entity_type"]),
                        "observation": [float(value) for value in row["observation"]],
                        "action_mask": mask,
                        "source_kind": "qwen_visited_dagger",
                    }


def _from_chunk_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "group_id": row["group_id"],
        "map": row["map"],
        "arm": row["arm"],
        "mirrored": bool(row["mirrored"]),
        "source_state_sha256": row["source_state_sha256"],
        "step": int(row["start_step"]),
        "entity_id": int(row["entity_id"]),
        "entity_type": int(row["entity_type"]),
        "observation": [float(value) for value in row["observation"]],
        "action_mask": [int(value) for value in row["action_mask"]],
        "captured_ppo_action": int(row["teacher_actions"][0]),
        "source_kind": "successful_ppo_trajectory",
    }


def _mirror(row: dict[str, Any]) -> dict[str, Any]:
    mirrored = dict(row)
    mirrored["sample_id"] = f"{row['sample_id']}-soft-mirror"
    mirrored["mirrored"] = not bool(row.get("mirrored", False))
    mirrored["observation"] = [float(value) for value in mirror_observation(row["observation"])]
    mirrored["action_mask"] = list(reversed(row["action_mask"]))
    mirrored["source_kind"] = f"{row['source_kind']}_mirror"
    mirrored.pop("captured_ppo_action", None)
    return mirrored


def _deduplicate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    unique: dict[tuple[str, bool], dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        key = (str(row["source_state_sha256"]), bool(row["mirrored"]))
        if key in unique:
            duplicates += 1
        else:
            unique[key] = row
    return list(unique.values()), duplicates


def _label_rows(
    rows: list[dict[str, Any]], teacher: FrozenPPOTeacher, batch_size: int
) -> tuple[list[dict[str, Any]], int]:
    knowledge = KnowledgeBase()
    disagreement = 0
    labelled = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        observations = np.asarray([row["observation"] for row in batch], dtype=np.float32)
        masks = np.asarray([row["action_mask"] for row in batch], dtype=np.bool_)
        labels = teacher.label_batch(observations, masks)
        for index, source in enumerate(batch):
            row = dict(source)
            action = int(labels["actions"][index])
            captured = row.get("captured_ppo_action")
            if captured is not None and int(captured) != action:
                disagreement += 1
            row.update(
                schema_version=SCHEMA_VERSION,
                horizon=1,
                teacher_action=action,
                teacher_logits=[float(value) for value in labels["logits"][index]],
                teacher_probabilities=[
                    float(value) for value in labels["probabilities"][index]
                ],
                teacher_value=float(labels["values"][index]),
                knowledge_version=knowledge.version,
                knowledge_sha256=knowledge.sha256,
                messages=[
                    {"role": "system", "content": knowledge.chunk_prompt(1)},
                    {
                        "role": "user",
                        "content": serialize_chunk_observation(
                            row["observation"],
                            1,
                            [i for i, allowed in enumerate(row["action_mask"]) if allowed],
                        ),
                    },
                    {"role": "assistant", "content": f"ACT:{action}"},
                ],
            )
            labelled.append(row)
    return labelled, disagreement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dagger-root", type=Path)
    parser.add_argument("--dagger-map", default="E04")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    if args.dagger_root is not None and not args.dagger_map:
        parser.error("--dagger-map is required with --dagger-root")
    args.output_root.mkdir(parents=True)
    teacher = FrozenPPOTeacher(threads=args.threads)
    all_rows: dict[str, list[dict[str, Any]]] = {}
    duplicates = {}
    disagreements = {}
    summaries = {}
    for split in ("train", "validation", "test"):
        source = [_from_chunk_row(row) for row in _rows(args.source_data_root / f"{split}.jsonl")]
        if args.dagger_root is not None:
            source = [row for row in source if row["map"] != args.dagger_map]
        if split == "train" and args.dagger_root is not None:
            dagger = list(_dagger_rows(args.dagger_root, args.dagger_map))
            source.extend(dagger)
            source.extend(_mirror(row) for row in dagger)
        source, duplicates[split] = _deduplicate(source)
        labelled, disagreements[split] = _label_rows(source, teacher, args.batch_size)
        all_rows[split] = labelled
        with (args.output_root / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for row in labelled:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        actions = Counter(int(row["teacher_action"]) for row in labelled)
        entropies = []
        for row in labelled:
            probability = np.asarray(row["teacher_probabilities"], dtype=np.float64)
            nonzero = probability[probability > 0.0]
            entropies.append(float(-(nonzero * np.log(nonzero)).sum()))
        summaries[split] = {
            "rows": len(labelled),
            "maps": sorted({row["map"] for row in labelled}),
            "source_kinds": dict(sorted(Counter(row["source_kind"] for row in labelled).items())),
            "teacher_action_counts": {str(action): actions[action] for action in range(3)},
            "teacher_entropy_mean": statistics.fmean(entropies),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "horizon": 1,
        "source_data_root": str(args.source_data_root.resolve()),
        "dagger_root": str(args.dagger_root.resolve()) if args.dagger_root else None,
        "dagger_map_promoted_to_train": args.dagger_map if args.dagger_root else None,
        "teacher_model_path": str(teacher.model_path),
        "teacher_model_sha256": teacher.model_sha256,
        "teacher_algorithm": teacher.policy.algorithm_name,
        "duplicates_removed": duplicates,
        "captured_teacher_disagreements": disagreements,
        "summaries": summaries,
        "limitations": [
            "policy distillation remains teacher imitation and cannot establish policy improvement",
            "E04 is adaptation data after DAgger and is excluded from validation/test",
            "M01 and M02 remain held out for final evaluation",
        ],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
