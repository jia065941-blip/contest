"""Attach PPO soft distributions to H=4 teacher and DAgger trajectories."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np

from .build_chunk_sft_data import contiguous_windows
from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_chunk_observation
from .knowledge import KnowledgeBase
from .ppo_teacher import FrozenPPOTeacher


SCHEMA_VERSION = "qwen-motion-soft-chunk-distill-data-v1"


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _dagger_trace_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def _dagger_chunk(
    window: tuple[dict[str, Any], ...], map_name: str, mirrored: bool
) -> dict[str, Any]:
    observations = []
    masks = []
    for source in window:
        values = (
            mirror_observation(source["observation"])
            if mirrored
            else source["observation"]
        )
        observations.append([float(value) for value in values])
        mask = [int(value) for value in source["action_mask"]]
        masks.append(list(reversed(mask)) if mirrored else mask)
    hashes = [str(row["state_sha256"]) for row in window]
    sample_id = hashlib.sha256(
        f"dagger-h4:{map_name}:{':'.join(hashes)}:{int(mirrored)}".encode("ascii")
    ).hexdigest()
    return {
        "sample_id": sample_id,
        "split": "train",
        "group_id": f"dagger:{map_name}",
        "map": map_name,
        "arm": "qwen_dagger",
        "mirrored": mirrored,
        "source_state_sha256": hashes[0],
        "source_state_sha256s": hashes,
        "start_step": int(window[0]["step"]),
        "entity_id": int(window[0]["entity_id"]),
        "entity_type": int(window[0]["entity_type"]),
        "horizon": len(window),
        "observation": observations[0],
        "teacher_observations": observations,
        "action_mask": masks[0],
        "teacher_action_masks": masks,
        "source_kind": "qwen_visited_dagger_mirror" if mirrored else "qwen_visited_dagger",
    }


def _label(
    rows: list[dict[str, Any]], teacher: FrozenPPOTeacher, batch_size: int
) -> tuple[list[dict[str, Any]], int]:
    knowledge = KnowledgeBase()
    flat_observations = []
    flat_masks = []
    for row in rows:
        flat_observations.extend(row["teacher_observations"])
        flat_masks.extend(row["teacher_action_masks"])
    labelled_flat = []
    for start in range(0, len(flat_observations), batch_size):
        result = teacher.label_batch(
            np.asarray(flat_observations[start : start + batch_size], dtype=np.float32),
            np.asarray(flat_masks[start : start + batch_size], dtype=np.bool_),
        )
        for index in range(len(result["actions"])):
            labelled_flat.append(
                {
                    "action": int(result["actions"][index]),
                    "logits": [float(value) for value in result["logits"][index]],
                    "probabilities": [
                        float(value) for value in result["probabilities"][index]
                    ],
                    "value": float(result["values"][index]),
                }
            )
    labelled = []
    disagreements = 0
    cursor = 0
    for source in rows:
        horizon = int(source["horizon"])
        targets = labelled_flat[cursor : cursor + horizon]
        cursor += horizon
        actions = [target["action"] for target in targets]
        captured = source.get("teacher_actions")
        if captured is not None:
            disagreements += sum(
                int(int(left) != int(right)) for left, right in zip(captured, actions)
            )
        row = dict(source)
        row.update(
            schema_version=SCHEMA_VERSION,
            teacher_actions=actions,
            teacher_logits_sequence=[target["logits"] for target in targets],
            teacher_probabilities_sequence=[
                target["probabilities"] for target in targets
            ],
            teacher_values=[target["value"] for target in targets],
            teacher_target="ACT:" + "".join(map(str, actions)),
            knowledge_version=knowledge.version,
            knowledge_sha256=knowledge.sha256,
        )
        allowed = [i for i, value in enumerate(row["action_mask"]) if value]
        row["messages"] = [
            {"role": "system", "content": knowledge.chunk_prompt(horizon)},
            {
                "role": "user",
                "content": serialize_chunk_observation(
                    row["observation"], horizon, allowed
                ),
            },
            {"role": "assistant", "content": row["teacher_target"]},
        ]
        row.setdefault("source_kind", "successful_ppo_trajectory")
        labelled.append(row)
    return labelled, disagreements


def _dedup(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    unique = {}
    duplicates = 0
    for row in rows:
        key = (
            tuple(str(value) for value in row["source_state_sha256s"]),
            bool(row["mirrored"]),
        )
        if key in unique:
            duplicates += 1
        else:
            unique[key] = row
    return list(unique.values()), duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dagger-root", type=Path)
    parser.add_argument("--dagger-map", default="E04")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    args.output_root.mkdir(parents=True)
    teacher = FrozenPPOTeacher(threads=args.threads)
    summaries = {}
    duplicates = {}
    disagreements = {}
    for split in ("train", "validation", "test"):
        rows = _load(args.source_data_root / f"{split}.jsonl")
        if args.dagger_root is not None:
            rows = [row for row in rows if row["map"] != args.dagger_map]
        if split == "train" and args.dagger_root is not None:
            windows = [
                window
                for window in contiguous_windows(
                    _dagger_trace_rows(args.dagger_root), args.horizon
                )
                if all(sum(int(value) for value in row["action_mask"]) > 1 for row in window)
            ]
            rows.extend(_dagger_chunk(window, args.dagger_map, False) for window in windows)
            rows.extend(_dagger_chunk(window, args.dagger_map, True) for window in windows)
        rows, duplicates[split] = _dedup(rows)
        labelled, disagreements[split] = _label(rows, teacher, args.batch_size)
        with (args.output_root / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for row in labelled:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        counts = [Counter(row["teacher_actions"][position] for row in labelled) for position in range(args.horizon)]
        entropies = []
        for row in labelled:
            for probabilities in row["teacher_probabilities_sequence"]:
                values = np.asarray(probabilities, dtype=np.float64)
                values = values[values > 0.0]
                entropies.append(float(-(values * np.log(values)).sum()))
        summaries[split] = {
            "rows": len(labelled),
            "maps": sorted({row["map"] for row in labelled}),
            "source_kinds": dict(sorted(Counter(row["source_kind"] for row in labelled).items())),
            "position_action_counts": [
                {str(action): count[action] for action in range(3)} for count in counts
            ],
            "teacher_entropy_mean": statistics.fmean(entropies),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "horizon": args.horizon,
        "source_data_root": str(args.source_data_root.resolve()),
        "dagger_root": str(args.dagger_root.resolve()) if args.dagger_root else None,
        "dagger_map_promoted_to_train": args.dagger_map if args.dagger_root else None,
        "teacher_model_path": str(teacher.model_path),
        "teacher_model_sha256": teacher.model_sha256,
        "duplicates_removed": duplicates,
        "captured_action_disagreements": disagreements,
        "summaries": summaries,
        "limitations": [
            "future observations are used only to generate teacher targets and never enter model input",
            "teacher-forced soft KL does not measure autoregressive takeover performance",
            "M01 and M02 remain held out",
        ],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
