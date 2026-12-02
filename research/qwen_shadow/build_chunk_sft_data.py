"""Build fixed-horizon ACT sequence SFT data from frozen-PPO traces."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .build_sft_data import _fork_step, _map_results, _trace_rows
from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_chunk_observation
from .knowledge import KnowledgeBase


SCHEMA_VERSION = "qwen-motion-chunk-sft-v1"


def contiguous_windows(
    rows: Iterable[dict[str, Any]], horizon: int
) -> list[tuple[dict[str, Any], ...]]:
    """Return per-entity windows with exactly adjacent simulator steps."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    grouped: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    conflicts: set[tuple[int, int]] = set()
    for row in rows:
        entity = int(row["entity_id"])
        step = int(row["step"])
        key = (entity, step)
        previous = grouped[entity].get(step)
        if previous is None:
            grouped[entity][step] = row
        elif int(previous["ppo_action"]) != int(row["ppo_action"]):
            conflicts.add(key)
    for entity, step in conflicts:
        grouped[entity].pop(step, None)
    windows: list[tuple[dict[str, Any], ...]] = []
    for by_step in grouped.values():
        for start in sorted(by_step):
            steps = tuple(start + offset for offset in range(horizon))
            if all(step in by_step for step in steps):
                windows.append(tuple(by_step[step] for step in steps))
    return windows


def _identity(
    map_name: str,
    arm: str,
    first: dict[str, Any],
    actions: tuple[int, ...],
    mirrored: bool,
) -> str:
    material = (
        f"{map_name}:{arm}:{first['entity_id']}:{first['step']}:"
        f"{first['state_sha256']}:{''.join(map(str, actions))}:{int(mirrored)}"
    )
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _chunk_row(
    window: tuple[dict[str, Any], ...],
    *,
    map_name: str,
    arm: str,
    score: float,
    split: str,
    knowledge: KnowledgeBase,
    mirrored: bool,
    teacher_source: str,
) -> dict[str, Any]:
    first = window[0]
    teacher_observations = []
    for source in window:
        values = (
            mirror_observation(source["observation"])
            if mirrored
            else source["observation"]
        )
        teacher_observations.append([float(value) for value in values])
    observation = teacher_observations[0]
    actions = tuple(int(row["ppo_action"]) for row in window)
    masks = tuple(tuple(int(value) for value in row["action_mask"]) for row in window)
    if mirrored:
        actions = tuple(ACTION_MIRROR[action] for action in actions)
        masks = tuple(tuple(reversed(mask)) for mask in masks)
    for action, mask in zip(actions, masks):
        if not mask[action]:
            raise ValueError("teacher action is illegal in its source step")
    horizon = len(actions)
    allowed = [index for index, value in enumerate(masks[0]) if value]
    target = "ACT:" + "".join(map(str, actions))
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": _identity(map_name, arm, first, actions, mirrored),
        "split": split,
        "group_id": f"{map_name}:{arm}",
        "map": map_name,
        "arm": arm,
        "map_score": score,
        "mirrored": mirrored,
        "source_state_sha256": first["state_sha256"],
        "source_state_sha256s": [row["state_sha256"] for row in window],
        "start_step": int(first["step"]),
        "entity_id": int(first["entity_id"]),
        "entity_type": int(first["entity_type"]),
        "horizon": horizon,
        "observation": observation,
        "teacher_observations": teacher_observations,
        "action_mask": list(masks[0]),
        "teacher_actions": list(actions),
        "teacher_action_masks": [list(mask) for mask in masks],
        "teacher_target": target,
        "teacher_source": teacher_source,
        "contains_forced_action": any(sum(mask) == 1 for mask in masks),
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
        "messages": [
            {"role": "system", "content": knowledge.chunk_prompt(horizon)},
            {
                "role": "user",
                "content": serialize_chunk_observation(observation, horizon, allowed),
            },
            {"role": "assistant", "content": target},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-maps", nargs="+", required=True)
    parser.add_argument("--validation-maps", nargs="+", required=True)
    parser.add_argument("--test-maps", nargs="+", required=True)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--minimum-score", type=float, default=99.999999)
    parser.add_argument("--max-per-group", type=int, default=10000)
    parser.add_argument("--no-train-mirror", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.horizon <= 16:
        parser.error("--horizon must be in [1, 16]")
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    split_maps = {
        "train": set(args.train_maps),
        "validation": set(args.validation_maps),
        "test": set(args.test_maps),
    }
    all_maps = [name for names in split_maps.values() for name in names]
    if len(all_maps) != len(set(all_maps)):
        parser.error("a map may belong to only one split")

    knowledge = KnowledgeBase()
    accepted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_groups: set[str] = set()
    excluded: list[dict[str, Any]] = []
    source_schema_versions: set[str] = set()
    args.output_root.mkdir(parents=True)

    for run_root in args.run_root:
        results = _map_results(run_root)
        for split, maps in split_maps.items():
            for map_name in sorted(maps & results.keys()):
                result = results[map_name]
                traces = list(_trace_rows(run_root, map_name))
                source_schema_versions.update(
                    str(row.get("schema_version", "unknown")) for row in traces
                )
                fork_step = _fork_step(run_root, result)
                actual_arms = (
                    tuple(result["policies"])
                    if int(result["actual_trajectories"]) > 1
                    else ("merged",)
                )
                for arm in actual_arms:
                    group_id = f"{map_name}:{arm}"
                    if group_id in seen_groups:
                        continue
                    seen_groups.add(group_id)
                    score = float(result["policies"][arm]["score"])
                    if split == "train" and score < args.minimum_score:
                        excluded.append(
                            {"group_id": group_id, "score": score, "reason": "score_below_gate"}
                        )
                        continue
                    teacher_source = (
                        "successful_frozen_ppo"
                        if score >= args.minimum_score
                        else "completed_frozen_ppo_evaluation_only"
                    )
                    rows = [row for row in traces if row["arm"] == arm]
                    if arm != "merged" and fork_step is not None:
                        rows.extend(
                            row
                            for row in traces
                            if row["arm"] == "merged" and int(row["step"]) <= fork_step
                        )
                    windows = contiguous_windows(rows, args.horizon)
                    windows.sort(
                        key=lambda window: (
                            int(window[0]["entity_id"]),
                            int(window[0]["step"]),
                            str(window[0]["state_sha256"]),
                        )
                    )
                    for window in windows[: args.max_per_group]:
                        accepted[split].append(
                            _chunk_row(
                                window,
                                map_name=map_name,
                                arm=arm,
                                score=score,
                                split=split,
                                knowledge=knowledge,
                                mirrored=False,
                                teacher_source=teacher_source,
                            )
                        )
                        if split == "train" and not args.no_train_mirror:
                            accepted[split].append(
                                _chunk_row(
                                    window,
                                    map_name=map_name,
                                    arm=arm,
                                    score=score,
                                    split=split,
                                    knowledge=knowledge,
                                    mirrored=True,
                                    teacher_source=teacher_source,
                                )
                            )

    missing = sorted(set(all_maps) - {group.split(":", 1)[0] for group in seen_groups})
    if missing:
        raise ValueError(f"requested maps have no complete result: {missing}")

    deduplication = {}
    for split, rows in accepted.items():
        unique: dict[tuple[tuple[str, ...], bool], dict[str, Any]] = {}
        conflicts: set[tuple[tuple[str, ...], bool]] = set()
        duplicates = 0
        for row in rows:
            key = (
                tuple(str(value) for value in row["source_state_sha256s"]),
                bool(row["mirrored"]),
            )
            if key in conflicts:
                continue
            previous = unique.get(key)
            if previous is None:
                unique[key] = row
            elif previous["teacher_actions"] == row["teacher_actions"]:
                duplicates += 1
            else:
                conflicts.add(key)
                del unique[key]
        accepted[split] = list(unique.values())
        deduplication[split] = {
            "identical_windows_removed": duplicates,
            "conflicting_windows_removed": len(conflicts),
        }

    summaries = {}
    for split in ("train", "validation", "test"):
        rows = accepted[split]
        if not rows:
            raise ValueError(f"split {split} has no contiguous horizon-{args.horizon} rows")
        path = args.output_root / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        position_counts = []
        for position in range(args.horizon):
            counts = Counter(row["teacher_actions"][position] for row in rows)
            position_counts.append({str(action): counts[action] for action in range(3)})
        summaries[split] = {
            "rows": len(rows),
            "groups": dict(sorted(Counter(row["group_id"] for row in rows).items())),
            "position_action_counts": position_counts,
            "mirrored_rows": sum(bool(row["mirrored"]) for row in rows),
            "rows_with_forced_action": sum(bool(row["contains_forced_action"]) for row in rows),
        }

    full_capture = source_schema_versions == {"qwen-shadow-v2"}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "horizon": args.horizon,
        "source_runs": [str(path.resolve()) for path in args.run_root],
        "source_schema_versions": sorted(source_schema_versions),
        "full_motion_stream_capture": full_capture,
        "minimum_map_arm_score": args.minimum_score,
        "score_gate_applies_to": "train only",
        "split_maps": {key: sorted(value) for key, value in split_maps.items()},
        "group_leakage": False,
        "train_mirror_augmentation": not args.no_train_mirror,
        "deduplication": deduplication,
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
        "excluded_groups": excluded,
        "summaries": summaries,
        "limitations": [
            "teacher labels are frozen PPO actions, not counterfactual-optimal actions",
            "future observations are never included in the model input",
            "old qwen-shadow-v1 traces omit one-hot masks and therefore yield only contiguous multi-choice subsequences"
            if not full_capture
            else "runtime must still revalidate every predicted action against the current mask",
        ],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
