"""Build leakage-safe Qwen motion SFT data from successful PPO shadow arms."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any, Iterable

from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_observation
from .knowledge import KnowledgeBase


SCHEMA_VERSION = "qwen-motion-sft-v1"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _map_results(run_root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(run_root.glob("*.json")):
        payload = _json(path)
        if payload.get("status") == "complete" and "map" in payload and "policies" in payload:
            result[str(payload["map"])] = payload
    return result


def _trace_rows(run_root: Path, map_name: str) -> Iterable[dict[str, Any]]:
    root = run_root / "qwen_shadow_inputs" / map_name
    for path in sorted(root.glob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _fork_step(run_root: Path, result: dict[str, Any]) -> int | None:
    if not result.get("event_triggered"):
        return None
    archive = run_root / "archives" / result["archive"]["path"]
    with tarfile.open(archive) as stream:
        member = stream.getmember("snapshot.json")
        handle = stream.extractfile(member)
        if handle is None:
            raise ValueError(f"cannot read snapshot.json from {archive}")
        return int(json.load(handle)["step"])


def _identity(
    map_name: str,
    arm: str,
    state_sha: str,
    step: int,
    entity_id: int,
    mirrored: bool,
) -> str:
    return hashlib.sha256(
        f"{map_name}:{arm}:{state_sha}:{step}:{entity_id}:{int(mirrored)}".encode(
            "ascii"
        )
    ).hexdigest()


def _sft_row(
    source: dict[str, Any],
    *,
    map_name: str,
    arm: str,
    score: float,
    split: str,
    knowledge: KnowledgeBase,
    mirrored: bool,
    teacher_source: str,
) -> dict[str, Any]:
    observation = mirror_observation(source["observation"]) if mirrored else source["observation"]
    observation = [float(value) for value in observation]
    action = (
        ACTION_MIRROR[int(source["ppo_action"])]
        if mirrored
        else int(source["ppo_action"])
    )
    mask = list(reversed(source["action_mask"])) if mirrored else list(source["action_mask"])
    if not mask[action]:
        raise ValueError("teacher action is illegal after augmentation")
    current_rule = knowledge.decide(observation)
    identity = _identity(
        map_name,
        arm,
        source["state_sha256"],
        int(source["step"]),
        int(source["entity_id"]),
        mirrored,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": identity,
        "split": split,
        "group_id": f"{map_name}:{arm}",
        "map": map_name,
        "arm": arm,
        "map_score": score,
        "mirrored": mirrored,
        "source_state_sha256": source["state_sha256"],
        "step": int(source["step"]),
        "entity_type": int(source["entity_type"]),
        "observation": observation,
        "action_mask": [int(value) for value in mask],
        "teacher_action": action,
        "teacher_source": teacher_source,
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
        "rule_action": current_rule.action,
        "rule_reasons": list(current_rule.reasons),
        "messages": [
            {"role": "system", "content": knowledge.prompt()},
            {"role": "user", "content": serialize_observation(observation)},
            {"role": "assistant", "content": str(action)},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-maps", nargs="+", required=True)
    parser.add_argument("--validation-maps", nargs="+", required=True)
    parser.add_argument("--test-maps", nargs="+", required=True)
    parser.add_argument("--minimum-score", type=float, default=99.999999)
    parser.add_argument("--max-per-group", type=int, default=5000)
    parser.add_argument("--no-train-mirror", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    split_maps = {
        "train": set(args.train_maps),
        "validation": set(args.validation_maps),
        "test": set(args.test_maps),
    }
    all_maps = [item for values in split_maps.values() for item in values]
    if len(all_maps) != len(set(all_maps)):
        parser.error("a map may belong to only one split")
    knowledge = KnowledgeBase()
    args.output_root.mkdir(parents=True)
    accepted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded = []
    seen_groups: set[str] = set()
    for run_root in args.run_root:
        results = _map_results(run_root)
        for split, maps in split_maps.items():
            for map_name in sorted(maps & results.keys()):
                result = results[map_name]
                traces = list(_trace_rows(run_root, map_name))
                fork_step = _fork_step(run_root, result)
                actual_arms = (
                    tuple(result["policies"])
                    if int(result["actual_trajectories"]) > 1
                    else ("merged",)
                )
                for arm in actual_arms:
                    outcome = result["policies"][arm]
                    group_id = f"{map_name}:{arm}"
                    if group_id in seen_groups:
                        continue
                    seen_groups.add(group_id)
                    score = float(outcome["score"])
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
                    rows.sort(key=lambda row: (row["state_sha256"], row["step"], row["entity_id"]))
                    rows = rows[: args.max_per_group]
                    for source in rows:
                        accepted[split].append(
                            _sft_row(
                                source,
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
                                _sft_row(
                                    source,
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
        by_state: dict[tuple[str, bool], dict[str, Any]] = {}
        conflicts: set[tuple[str, bool]] = set()
        duplicates = 0
        for row in rows:
            key = (row["source_state_sha256"], bool(row["mirrored"]))
            if key in conflicts:
                continue
            previous = by_state.get(key)
            if previous is None:
                by_state[key] = row
            elif previous["teacher_action"] == row["teacher_action"]:
                duplicates += 1
            else:
                conflicts.add(key)
                del by_state[key]
        accepted[split] = list(by_state.values())
        deduplication[split] = {
            "identical_rows_removed": duplicates,
            "conflicting_states_removed": len(conflicts),
        }
    summaries = {}
    for split in ("train", "validation", "test"):
        rows = accepted[split]
        if not rows:
            raise ValueError(f"split {split} has no admitted rows")
        path = args.output_root / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        actions = Counter(row["teacher_action"] for row in rows)
        groups = Counter(row["group_id"] for row in rows)
        summaries[split] = {
            "rows": len(rows),
            "groups": dict(sorted(groups.items())),
            "action_counts": {str(action): actions[action] for action in range(3)},
            "mirrored_rows": sum(bool(row["mirrored"]) for row in rows),
            "teacher_rule_agreement": sum(
                row["teacher_action"] == row["rule_action"] for row in rows
            )
            / len(rows),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "source_runs": [str(path.resolve()) for path in args.run_root],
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
            "map-arm score gates teacher admission but do not assign per-state causal credit",
            "full native held-out evaluation is required before any online replacement",
        ],
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["summaries"], ensure_ascii=False))


if __name__ == "__main__":
    main()
