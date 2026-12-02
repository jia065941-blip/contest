"""Frozen V12-R3 soft-label access and CPU latency benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Iterable

import numpy as np


REPO = Path(__file__).resolve().parents[2]
R3_ROOT = REPO / "releases" / "merged_hp_seed2_20261101" / "app" / "r3"
MODEL_PATH = R3_ROOT / "model.pt"
if str(R3_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_ROOT))


class FrozenPPOTeacher:
    """Expose the immutable actor distribution without changing its weights."""

    def __init__(self, model_path: Path = MODEL_PATH, *, threads: int = 1) -> None:
        import torch
        from r3_runtime.set_attention_ppo import SetAttentionLocalAvoidPPO

        torch.set_num_threads(int(threads))
        self.torch = torch
        self.policy, self.environment_config, self.payload = (
            SetAttentionLocalAvoidPPO.load(model_path, device="cpu")
        )
        self.policy.network.eval()
        self.model_path = Path(model_path)
        self.model_sha256 = _sha256(self.model_path)
        self.actor_dim = int(self.policy.config.actor_obs_dim)
        self.critic_dim = int(self.policy.config.critic_state_dim)

    def label_batch(
        self, observations: np.ndarray, action_masks: np.ndarray
    ) -> dict[str, np.ndarray]:
        torch = self.torch
        values = np.asarray(observations, dtype=np.float32)
        masks = np.asarray(action_masks, dtype=np.bool_)
        if values.ndim != 2 or values.shape[1] != self.actor_dim:
            raise ValueError(f"expected [N,{self.actor_dim}] observations")
        if masks.shape != (values.shape[0], 3) or not np.all(masks.any(axis=1)):
            raise ValueError("action masks must have shape [N,3] and one legal action")
        actor = torch.as_tensor(values, dtype=torch.float32)
        critic_values = np.zeros((values.shape[0], self.critic_dim), dtype=np.float32)
        critic_values[:, : self.actor_dim] = values
        critic = torch.as_tensor(critic_values, dtype=torch.float32)
        mask_tensor = torch.as_tensor(masks, dtype=torch.bool)
        with torch.inference_mode():
            raw_logits = self.policy.network.actor_logits(actor)
            masked_logits = raw_logits.masked_fill(
                ~mask_tensor, torch.finfo(raw_logits.dtype).min
            )
            probabilities = torch.softmax(masked_logits, dim=-1)
            values_out = self.policy.network.value(critic)
        return {
            "logits": raw_logits.cpu().numpy(),
            "masked_logits": masked_logits.cpu().numpy(),
            "probabilities": probabilities.cpu().numpy(),
            "values": values_out.cpu().numpy(),
            "actions": torch.argmax(masked_logits, dim=-1).cpu().numpy(),
        }

    def select_action(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        critic_state = np.zeros(self.critic_dim, dtype=np.float32)
        critic_state[: self.actor_dim] = np.asarray(observation, dtype=np.float32)
        result = self.policy.act(
            np.asarray(observation, dtype=np.float32),
            critic_state,
            deterministic=True,
            update_normalizer=False,
            action_masks=np.asarray(action_mask, dtype=np.bool_),
        )
        return int(np.asarray(result[0]).item())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trace_rows(root: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if len(row.get("observation", ())) == 85:
                        yield row


def _percentiles(milliseconds: list[float]) -> dict[str, float]:
    values = np.asarray(milliseconds, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "median_ms": float(np.quantile(values, 0.5)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "p99_ms": float(np.quantile(values, 0.99)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    rows = list(_trace_rows(args.input_root))
    if not rows:
        raise ValueError("no 85-D trace rows found")
    rows = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{row.get('state_sha256')}:{row.get('entity_id')}:{row.get('step')}".encode()
        ).digest(),
    )[: args.samples]
    observations = np.asarray([row["observation"] for row in rows], dtype=np.float32)
    masks = np.asarray([row["action_mask"] for row in rows], dtype=np.bool_)
    teacher = FrozenPPOTeacher(threads=args.threads)
    for index in range(min(args.warmup, len(rows))):
        teacher.select_action(observations[index], masks[index])

    complete_ms = []
    actions = []
    for observation, mask in zip(observations, masks):
        started = time.perf_counter_ns()
        actions.append(teacher.select_action(observation, mask))
        complete_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    actor_ms = []
    torch = teacher.torch
    for observation in observations:
        tensor = torch.as_tensor(observation, dtype=torch.float32)
        started = time.perf_counter_ns()
        with torch.inference_mode():
            teacher.policy.network.actor_logits(tensor)
        actor_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    batch_results = {}
    for batch_size in (1, 8, 32, 128, 512):
        elapsed = []
        for start in range(0, len(observations), batch_size):
            batch = observations[start : start + batch_size]
            if not len(batch):
                continue
            began = time.perf_counter_ns()
            teacher.label_batch(batch, masks[start : start + batch_size])
            elapsed.append((time.perf_counter_ns() - began) / 1_000_000.0)
        batch_results[str(batch_size)] = {
            **_percentiles(elapsed),
            "mean_ms_per_state": sum(elapsed) / len(observations),
        }

    reported_teacher = [int(row["ppo_action"]) for row in rows if "ppo_action" in row]
    agreement = None
    if len(reported_teacher) == len(actions):
        agreement = sum(a == b for a, b in zip(actions, reported_teacher)) / len(actions)
    report = {
        "schema_version": "v12-r3-latency-benchmark-v1",
        "status": "complete",
        "model_path": str(teacher.model_path),
        "model_sha256": teacher.model_sha256,
        "threads": args.threads,
        "samples": len(rows),
        "warmup": min(args.warmup, len(rows)),
        "complete_act_including_critic": _percentiles(complete_ms),
        "actor_only": _percentiles(actor_ms),
        "batched_actor_and_critic": batch_results,
        "captured_action_agreement": agreement,
        "input_root": str(args.input_root.resolve()),
        "limitations": [
            "CPU timing is host- and thread-count-specific",
            "complete act includes actor, critic, masking, distribution, and numpy conversion",
            "observation encoding and simulator time are excluded",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
