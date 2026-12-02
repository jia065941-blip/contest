"""Build outcome-aware H=1 DAgger data from a competition Qwen rollout."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_chunk_observation
from .knowledge import KnowledgeBase
from .ppo_teacher import FrozenPPOTeacher


SCHEMA_VERSION = "qwen-motion-competition-dagger-v1"


def _rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _stable_key(seed: int, value: str) -> bytes:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()


def _balanced_select(
    rows: list[dict[str, Any]], maximum: int, seed: int
) -> list[dict[str, Any]]:
    """Keep outcome windows first, then balance remaining teacher actions."""

    if maximum <= 0 or len(rows) <= maximum:
        return rows
    ordered = sorted(
        rows,
        key=lambda row: (
            int(row.get("priority_tier", 4)),
            _stable_key(seed, str(row["sample_id"])),
        ),
    )
    mandatory = [row for row in ordered if int(row.get("priority_tier", 4)) <= 1]
    if len(mandatory) >= maximum:
        return mandatory[:maximum]
    selected = list(mandatory)
    selected_ids = {row["sample_id"] for row in selected}
    remaining = [row for row in ordered if row["sample_id"] not in selected_ids]
    by_action = {
        action: [row for row in remaining if int(row["teacher_action"]) == action]
        for action in range(3)
    }
    quota = maximum // 3
    counts = Counter(int(row["teacher_action"]) for row in selected)
    for action in range(3):
        needed = max(0, quota - counts[action])
        selected.extend(by_action[action][:needed])
    selected_ids = {row["sample_id"] for row in selected}
    for row in ordered:
        if len(selected) >= maximum:
            break
        if row["sample_id"] not in selected_ids:
            selected.append(row)
            selected_ids.add(row["sample_id"])
    return selected


def _trace_rows(root: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                mask = [int(value) for value in row["action_mask"]]
                if (
                    len(row.get("observation", ())) == 85
                    and sum(mask) > 1
                    and row.get("action_source") == "qwen_h1_batch"
                ):
                    yield row


def _label(
    rows: list[dict[str, Any]],
    *,
    teacher: FrozenPPOTeacher,
    outcomes: dict[int, dict[str, Any]],
    map_name: str,
    batch_size: int,
    intercept_window: int,
    self_destruct_window: int,
) -> list[dict[str, Any]]:
    knowledge = KnowledgeBase()
    labelled = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        observations = np.asarray(
            [row["observation"] for row in batch], dtype=np.float32
        )
        masks = np.asarray(
            [row["action_mask"] for row in batch], dtype=np.bool_
        )
        labels = teacher.label_batch(observations, masks)
        for index, source in enumerate(batch):
            observation = [float(value) for value in source["observation"]]
            entity_id = int(source["entity_id"])
            outcome = outcomes[entity_id]
            step = int(source["step"])
            steps_to_end = int(outcome["end_step"]) - step
            teacher_action = int(labels["actions"][index])
            student_action = int(source["action"])
            end_reason = str(outcome["end_reason"])
            if end_reason == "intercepted" and 0 <= steps_to_end <= intercept_window:
                tier = 0
                source_kind = "pre_intercept_hard_window"
            elif (
                end_reason == "self_destruct_without_strike"
                and 0 <= steps_to_end <= self_destruct_window
            ):
                tier = 1
                source_kind = "pre_self_destruct_hard_window"
            elif student_action != teacher_action:
                tier = 2
                source_kind = "qwen_teacher_disagreement"
            elif teacher_action != 1:
                tier = 3
                source_kind = "teacher_maneuver_rehearsal"
            else:
                tier = 4
                source_kind = "uniform_qwen_visited_rehearsal"
            type_slot = int(np.argmax(np.asarray(observation[82:85])))
            allowed = [action for action, legal in enumerate(source["action_mask"]) if legal]
            sample_id = hashlib.sha256(
                f"competition:{map_name}:{source['state_sha256']}".encode("ascii")
            ).hexdigest()
            labelled.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": sample_id,
                    "split": "train",
                    "group_id": f"competition:{map_name}",
                    "map": map_name,
                    "arm": "r9_qwen_h1_dagger",
                    "mirrored": False,
                    "source_state_sha256": source["state_sha256"],
                    "step": step,
                    "entity_id": entity_id,
                    "entity_type": (21000, 21001, 21002)[type_slot],
                    "observation": observation,
                    "action_mask": [int(value) for value in source["action_mask"]],
                    "teacher_action": teacher_action,
                    "teacher_logits": [
                        float(value) for value in labels["logits"][index]
                    ],
                    "teacher_probabilities": [
                        float(value) for value in labels["probabilities"][index]
                    ],
                    "teacher_value": float(labels["values"][index]),
                    "student_action": student_action,
                    "student_probabilities": source.get("probabilities"),
                    "student_teacher_disagreement": student_action != teacher_action,
                    "end_reason": end_reason,
                    "steps_to_end": steps_to_end,
                    "priority_tier": tier,
                    "source_kind": source_kind,
                    "knowledge_version": knowledge.version,
                    "knowledge_sha256": knowledge.sha256,
                    "messages": [
                        {"role": "system", "content": knowledge.chunk_prompt(1)},
                        {
                            "role": "user",
                            "content": serialize_chunk_observation(
                                observation, 1, allowed
                            ),
                        },
                        {"role": "assistant", "content": f"ACT:{teacher_action}"},
                    ],
                }
            )
    return labelled


def _mirror(row: dict[str, Any]) -> dict[str, Any]:
    mirrored = dict(row)
    mirrored["sample_id"] = f"{row['sample_id']}-mirror"
    mirrored["mirrored"] = True
    mirrored["observation"] = [
        float(value) for value in mirror_observation(row["observation"])
    ]
    mirrored["action_mask"] = list(reversed(row["action_mask"]))
    mirrored["teacher_action"] = ACTION_MIRROR[int(row["teacher_action"])]
    mirrored["teacher_logits"] = list(reversed(row["teacher_logits"]))
    mirrored["teacher_probabilities"] = list(
        reversed(row["teacher_probabilities"])
    )
    mirrored["student_action"] = ACTION_MIRROR[int(row["student_action"])]
    if row.get("student_probabilities") is not None:
        mirrored["student_probabilities"] = list(
            reversed(row["student_probabilities"])
        )
    mirrored["source_kind"] = f"{row['source_kind']}_mirror"
    allowed = [
        action for action, legal in enumerate(mirrored["action_mask"]) if legal
    ]
    mirrored["messages"] = [
        row["messages"][0],
        {
            "role": "user",
            "content": serialize_chunk_observation(
                mirrored["observation"], 1, allowed
            ),
        },
        {"role": "assistant", "content": f"ACT:{mirrored['teacher_action']}"},
    ]
    return mirrored


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "teacher_action_counts": {
            str(action): Counter(int(row["teacher_action"]) for row in rows)[action]
            for action in range(3)
        },
        "source_kinds": dict(
            sorted(Counter(str(row.get("source_kind")) for row in rows).items())
        ),
        "end_reasons": dict(
            sorted(Counter(str(row.get("end_reason")) for row in rows).items())
        ),
        "mirrored_rows": sum(bool(row.get("mirrored")) for row in rows),
        "student_teacher_disagreements": sum(
            bool(row.get("student_teacher_disagreement")) for row in rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-root", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--map-name", default="competition-E01")
    parser.add_argument("--rehearsal-rows", type=int, default=2000)
    parser.add_argument("--hard-original-rows", type=int, default=3000)
    parser.add_argument("--intercept-window", type=int, default=64)
    parser.add_argument("--self-destruct-window", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    args.output_root.mkdir(parents=True)

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    outcomes = {
        int(row["platform_id"]): row
        for row in evaluation["red_missile_outcomes"]["per_platform"]
    }
    unique: dict[str, dict[str, Any]] = {}
    trace_rows = list(_trace_rows(args.trace_root))
    for row in trace_rows:
        unique.setdefault(str(row["state_sha256"]), row)
    teacher = FrozenPPOTeacher(threads=args.threads)
    labelled = _label(
        list(unique.values()),
        teacher=teacher,
        outcomes=outcomes,
        map_name=args.map_name,
        batch_size=args.batch_size,
        intercept_window=args.intercept_window,
        self_destruct_window=args.self_destruct_window,
    )
    selected = _balanced_select(labelled, args.hard_original_rows, args.seed)
    competition_rows = selected + [_mirror(row) for row in selected]

    rehearsal_source = _rows(args.source_data_root / "train.jsonl")
    rehearsal = _balanced_select(
        rehearsal_source, args.rehearsal_rows, args.seed + 1
    )
    train = rehearsal + competition_rows
    train.sort(key=lambda row: _stable_key(args.seed + 2, str(row["sample_id"])))
    for split, rows in (
        ("train", train),
        ("validation", _rows(args.source_data_root / "validation.jsonl")),
        ("test", _rows(args.source_data_root / "test.jsonl")),
    ):
        with (args.output_root / f"{split}.jsonl").open(
            "x", encoding="utf-8"
        ) as stream:
            for row in rows:
                stream.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "source_data_root": str(args.source_data_root.resolve()),
        "trace_root": str(args.trace_root.resolve()),
        "evaluation": str(args.evaluation.resolve()),
        "map_name": args.map_name,
        "teacher_model_path": str(teacher.model_path),
        "teacher_model_sha256": teacher.model_sha256,
        "teacher_algorithm": teacher.policy.algorithm_name,
        "raw_open_trace_rows": len(trace_rows),
        "unique_open_states": len(unique),
        "selected_competition_originals": len(selected),
        "rehearsal_rows": len(rehearsal),
        "intercept_window": args.intercept_window,
        "self_destruct_window": args.self_destruct_window,
        "seed": args.seed,
        "summaries": {
            "train": _summary(train),
            "competition_originals": _summary(selected),
            "validation": _summary(_rows(args.source_data_root / "validation.jsonl")),
            "test": _summary(_rows(args.source_data_root / "test.jsonl")),
        },
        "limitations": [
            "teacher imitation cannot exceed the frozen PPO teacher by itself",
            "competition E01 is adaptation data and cannot be reused as held-out evidence",
            "validation and test maps remain copied from the pre-existing frozen splits",
            "fresh corrected-gate native evaluation is required before promotion",
        ],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["summaries"], ensure_ascii=False))


if __name__ == "__main__":
    main()
