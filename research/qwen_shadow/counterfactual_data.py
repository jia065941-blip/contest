"""Generate rule-continuation three-action counterfactual training data.

This is a high-throughput local-encounter proxy built from the frozen R3
checkpoint's exact 85-D observation and environment configuration.  It is not
formal full-simulator evidence; full native runs remain the admission gate.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
import torch

from .features import serialize_observation
from .knowledge import KnowledgeBase


REPO = Path(__file__).resolve().parents[2]
R3_ROOT = REPO / "releases" / "merged_hp_seed2_20261101" / "app" / "r3"
CHECKPOINT = R3_ROOT / "model.pt"
SCHEMA_VERSION = "qwen-motion-counterfactual-v1"
ACTION_MIRROR = (2, 1, 0)

if str(R3_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_ROOT))

from r3_runtime.local_env import LocalAvoidConfig, wrap_angle  # noqa: E402
from r3_runtime.set_env import SetLocalAvoidEnv  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_config(path: Path = CHECKPOINT) -> tuple[LocalAvoidConfig, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("algorithm") != "local_avoid_set_attention_ppo_v1":
        raise ValueError("counterfactual generator requires the frozen set-attention R3 ABI")
    contract = payload.get("observation_contract") or {}
    if contract.get("actor_dim") != 85 or contract.get("max_threats") != 8:
        raise ValueError("unexpected frozen R3 observation contract")
    return LocalAvoidConfig(**payload["environment_config"]), payload


def mirror_observation(observation: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(observation, dtype=np.float32).copy()
    if values.shape != (85,):
        raise ValueError(f"expected 85 features, got {values.shape}")
    values[1] *= -1.0
    values[4] *= -1.0
    for slot in range(8):
        values[6 + 9 * slot + 2] *= -1.0
    values[[78, 80]] = values[[80, 78]]
    return values


def mirror_environment(environment: SetLocalAvoidEnv) -> SetLocalAvoidEnv:
    mirrored = copy.deepcopy(environment)
    mirrored.own_position = np.asarray(mirrored.own_position).copy()
    mirrored.own_position[1] *= -1.0
    mirrored.goal_position = np.asarray(mirrored.goal_position).copy()
    mirrored.goal_position[1] *= -1.0
    mirrored.own_heading = wrap_angle(-float(mirrored.own_heading))
    mirrored.previous_action = ACTION_MIRROR[int(mirrored.previous_action)]
    for bug in mirrored.bugs:
        bug["position"] = np.asarray(bug["position"]).copy()
        bug["position"][1] *= -1.0
        bug["heading"] = wrap_angle(-float(bug["heading"]))
    expected = mirror_observation(environment.get_actor_obs())
    actual = mirrored.get_actor_obs()
    if not np.allclose(expected, actual, rtol=0.0, atol=2e-6):
        error = float(np.max(np.abs(expected - actual)))
        raise RuntimeError(f"environment mirror changed the legal ABI: max error {error}")
    return mirrored


def branch_return(
    environment: SetLocalAvoidEnv,
    first_action: int,
    knowledge: KnowledgeBase,
    *,
    horizon: int,
    gamma: float,
) -> dict[str, Any]:
    branch = copy.deepcopy(environment)
    observation = branch.get_actor_obs()
    discounted_return = 0.0
    discount = 1.0
    terminal = "horizon"
    steps = 0
    final_info: dict[str, Any] = {}
    for offset in range(horizon):
        action = int(first_action) if offset == 0 else knowledge.decide(observation).action
        observation, reward, terminated, truncated, info = branch.step(action)
        discounted_return += discount * float(reward)
        discount *= gamma
        steps += 1
        final_info = info
        if terminated or truncated:
            if info.get("hit"):
                terminal = "hit"
            elif info.get("arrived"):
                terminal = "arrived"
            elif truncated:
                terminal = "truncated"
            else:
                terminal = "terminated"
            break
    return {
        "discounted_return": discounted_return,
        "steps": steps,
        "terminal": terminal,
        "hit": bool(final_info.get("hit", False)),
        "arrived": bool(final_info.get("arrived", False)),
        "evaded": bool(final_info.get("evaded", False)),
        "closest_bug_distance_m": float(
            final_info.get("closest_bug_distance_m", math.inf)
        ),
    }


def evaluate_state(
    environment: SetLocalAvoidEnv,
    knowledge: KnowledgeBase,
    *,
    horizon: int,
    gamma: float,
) -> tuple[list[dict[str, Any]], int, float]:
    outcomes = [
        branch_return(environment, action, knowledge, horizon=horizon, gamma=gamma)
        for action in range(3)
    ]
    returns = [float(item["discounted_return"]) for item in outcomes]
    order = sorted(range(3), key=lambda action: (-returns[action], action))
    return outcomes, order[0], returns[order[0]] - returns[order[1]]


def _state_id(split: str, seed: int, step: int, observation: list[float], mirrored: bool) -> str:
    payload = json.dumps(
        [split, seed, step, mirrored, observation],
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _finite(value: float | int | bool | str) -> float | int | bool | str | None:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _row(
    *,
    split: str,
    seed: int,
    episode_index: int,
    environment: SetLocalAvoidEnv,
    knowledge: KnowledgeBase,
    outcomes: list[dict[str, Any]],
    best_action: int,
    margin: float,
    horizon: int,
    gamma: float,
    mirrored: bool,
    parent_state_id: str | None,
) -> dict[str, Any]:
    observation = environment.get_actor_obs().astype(np.float32).tolist()
    state_id = _state_id(split, seed, environment.step_count, observation, mirrored)
    sanitized = [
        {key: _finite(value) for key, value in outcome.items()}
        for outcome in outcomes
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "state_id": state_id,
        "parent_state_id": parent_state_id,
        "split": split,
        "scenario_group": f"{split}-seed-{seed}",
        "scenario_seed": seed,
        "episode_index": episode_index,
        "step": int(environment.step_count),
        "mirrored": mirrored,
        "observation": observation,
        "state_text": serialize_observation(observation),
        "action_mask": [1, 1, 1],
        "rule_action": knowledge.decide(observation).action,
        "counterfactual_outcomes": sanitized,
        "best_action": int(best_action),
        "best_margin": float(margin),
        "ambiguous": bool(margin <= 1e-8),
        "branch_horizon": horizon,
        "gamma": gamma,
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
    }


def collect_split(
    *,
    split: str,
    seed_start: int,
    episodes: int,
    output: Path,
    config: LocalAvoidConfig,
    knowledge: KnowledgeBase,
    branch_horizon: int,
    gamma: float,
    decision_stride: int,
    max_decisions_per_episode: int,
    max_episode_steps: int,
) -> dict[str, Any]:
    counts = Counter()
    margins: list[float] = []
    symmetry_errors: list[float] = []
    with output.open("x", encoding="utf-8") as stream:
        for episode_index in range(episodes):
            seed = seed_start + episode_index
            environment = SetLocalAvoidEnv(
                copy.deepcopy(config),
                stage=3,
                seed=seed,
                threat_count_range=(0, 8),
                decoy_probability=0.15,
                delayed_wave_probability=0.30,
            )
            observation, _ = environment.reset(seed=seed)
            written = 0
            for _ in range(max_episode_steps):
                if (
                    environment.step_count % decision_stride == 0
                    and written < max_decisions_per_episode
                ):
                    outcomes, best_action, margin = evaluate_state(
                        environment,
                        knowledge,
                        horizon=branch_horizon,
                        gamma=gamma,
                    )
                    original = _row(
                        split=split,
                        seed=seed,
                        episode_index=episode_index,
                        environment=environment,
                        knowledge=knowledge,
                        outcomes=outcomes,
                        best_action=best_action,
                        margin=margin,
                        horizon=branch_horizon,
                        gamma=gamma,
                        mirrored=False,
                        parent_state_id=None,
                    )
                    mirror = mirror_environment(environment)
                    mirror_outcomes, mirror_best, mirror_margin = evaluate_state(
                        mirror,
                        knowledge,
                        horizon=branch_horizon,
                        gamma=gamma,
                    )
                    original_returns = [
                        float(item["discounted_return"]) for item in outcomes
                    ]
                    mirror_returns = [
                        float(item["discounted_return"]) for item in mirror_outcomes
                    ]
                    error = max(
                        abs(original_returns[action] - mirror_returns[ACTION_MIRROR[action]])
                        for action in range(3)
                    )
                    symmetry_errors.append(error)
                    if error > 2e-6:
                        raise RuntimeError(f"counterfactual mirror return error {error}")
                    mirrored_row = _row(
                        split=split,
                        seed=seed,
                        episode_index=episode_index,
                        environment=mirror,
                        knowledge=knowledge,
                        outcomes=mirror_outcomes,
                        best_action=mirror_best,
                        margin=mirror_margin,
                        horizon=branch_horizon,
                        gamma=gamma,
                        mirrored=True,
                        parent_state_id=original["state_id"],
                    )
                    original["parent_state_id"] = mirrored_row["state_id"]
                    for row in (original, mirrored_row):
                        stream.write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        )
                        counts["rows"] += 1
                        counts[f"best_action_{row['best_action']}"] += 1
                        counts[f"rule_action_{row['rule_action']}"] += 1
                        counts["ambiguous"] += int(row["ambiguous"])
                        margins.append(float(row["best_margin"]))
                    written += 1
                factual_action = knowledge.decide(observation).action
                observation, _, terminated, truncated, _ = environment.step(factual_action)
                if terminated or truncated:
                    break
            counts["episodes"] += 1
    return {
        "episodes": counts["episodes"],
        "rows": counts["rows"],
        "best_action_counts": {
            str(action): counts[f"best_action_{action}"] for action in range(3)
        },
        "rule_action_counts": {
            str(action): counts[f"rule_action_{action}"] for action in range(3)
        },
        "ambiguous_rows": counts["ambiguous"],
        "margin_mean": statistics.fmean(margins) if margins else None,
        "margin_median": statistics.median(margins) if margins else None,
        "symmetry_max_abs_return_error": max(symmetry_errors, default=0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=120)
    parser.add_argument("--validation-episodes", type=int, default=30)
    parser.add_argument("--test-episodes", type=int, default=30)
    parser.add_argument("--branch-horizon", type=int, default=40)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--decision-stride", type=int, default=4)
    parser.add_argument("--max-decisions-per-episode", type=int, default=32)
    parser.add_argument("--max-episode-steps", type=int, default=256)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error("--output-root must not already exist")
    if args.branch_horizon < 1 or not 0.0 < args.gamma <= 1.0:
        parser.error("invalid counterfactual horizon or gamma")
    args.output_root.mkdir(parents=True)
    config, checkpoint = checkpoint_config()
    knowledge = KnowledgeBase()
    splits = {
        "train": (10_000, args.train_episodes),
        "validation": (20_000, args.validation_episodes),
        "test": (30_000, args.test_episodes),
    }
    summaries = {}
    for split, (seed_start, episodes) in splits.items():
        summaries[split] = collect_split(
            split=split,
            seed_start=seed_start,
            episodes=episodes,
            output=args.output_root / f"{split}.jsonl",
            config=config,
            knowledge=knowledge,
            branch_horizon=args.branch_horizon,
            gamma=args.gamma,
            decision_stride=args.decision_stride,
            max_decisions_per_episode=args.max_decisions_per_episode,
            max_episode_steps=args.max_episode_steps,
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "scope": "local-encounter proxy; not formal full-simulator evidence",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": _sha256(CHECKPOINT),
        "checkpoint_algorithm": checkpoint["algorithm"],
        "checkpoint_training_source": checkpoint.get("metrics", {}).get(
            "training_source"
        ),
        "observation_contract": checkpoint["observation_contract"],
        "environment_config": config.to_dict(),
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
        "branch_horizon": args.branch_horizon,
        "gamma": args.gamma,
        "decision_stride": args.decision_stride,
        "max_decisions_per_episode": args.max_decisions_per_episode,
        "max_episode_steps": args.max_episode_steps,
        "split_seed_ranges": {
            split: [seed_start, seed_start + episodes - 1]
            for split, (seed_start, episodes) in splits.items()
        },
        "summaries": summaries,
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["summaries"], ensure_ascii=False))


if __name__ == "__main__":
    main()
