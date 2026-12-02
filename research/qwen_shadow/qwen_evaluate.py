"""Run frozen release maps with experimental Qwen ACT-chunk motion control."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import urllib.request


REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "releases" / "merged_hp_seed2_20261101"
FORMAL_ENTRY = RELEASE / "app" / "native_entry.py"
QWEN_ENTRY = Path(__file__).with_name("qwen_native_entry.py")


def _argument(name: str) -> Path:
    try:
        return Path(sys.argv[sys.argv.index(name) + 1]).resolve()
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{name} is required") from exc


def _health(endpoint: str, horizon: int) -> dict:
    with urllib.request.urlopen(endpoint.rstrip("/") + "/health", timeout=10) as response:
        health = json.loads(response.read())
    if health.get("status") != "ready" or not health.get("chunk_ready"):
        raise SystemExit(f"Qwen chunk service is not ready: {health}")
    if int(health.get("chunk_horizon", -1)) != horizon:
        raise SystemExit(
            f"Qwen adapter horizon {health.get('chunk_horizon')} != requested {horizon}"
        )
    return health


out = _argument("--out")
trace_root = out / "qwen_chunk_override_inputs"
endpoint = os.environ.get("QWEN_CHUNK_ENDPOINT", "http://127.0.0.1:18080")
horizon = int(os.environ.get("QWEN_CHUNK_HORIZON", "4"))
health = _health(endpoint, horizon)

sys.path.insert(0, str(RELEASE))
spec = importlib.util.spec_from_file_location(
    "frozen_release_evaluate_qwen_chunk", RELEASE / "evaluate.py"
)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
original_popen = subprocess.Popen


def experimental_collect(folder, map_name):
    """Mirror frozen collect(), tolerating only sub-ulp score serialization drift."""

    import matched

    comparison = module.read(folder / "comparison.json")
    if comparison["status"] != "complete":
        raise ValueError(
            "Failed native comparison: "
            + str(comparison.get("errors", comparison.get("error")))
        )
    if comparison["event_triggered"]:
        errors = matched.validate_audits(
            comparison["snapshot"], comparison["branches"], module.ARMS
        )
        if errors:
            raise ValueError(errors)
        returns = {}
        for arm in module.ARMS:
            result = module.validate(
                folder / "branches" / arm, arm, comparison["event"]
            )
            branch = comparison["branches"][arm]
            if not math.isclose(
                result["score"], branch["final_score"], rel_tol=0.0, abs_tol=1e-12
            ):
                raise AssertionError("cross-file score mismatch exceeds 1e-12")
            assert result["steps"] == branch["steps"]
            assert result["termination"] == branch["termination"]
            returns[arm] = result
        actual = 2
    else:
        result = module.validate(folder, "merged", None)
        if not math.isclose(
            result["score"], comparison["score"], rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError("cross-file score mismatch exceeds 1e-12")
        returns = {arm: dict(result) for arm in module.ARMS}
        actual = 1
    return {
        "map": map_name,
        "seed": 2,
        "status": "complete",
        "policies": returns,
        "actual_trajectories": actual,
        "event_triggered": comparison["event_triggered"],
        "hp_gain": returns["merged_hp"]["score"] - returns["merged"]["score"],
        "no_divergence_note": (
            None
            if actual == 2
            else "One actual command-equivalent trajectory, not two simulations"
        ),
    }


# This wrapper is already outside the formal protocol because it replaces the
# low-level actor.  Keep the frozen file untouched and relax only its exact
# cross-file float comparison for these experimental runs.
module.collect = experimental_collect


def qwen_popen(command, *args, **kwargs):
    command = list(command)
    if str(FORMAL_ENTRY) in command:
        command[command.index(str(FORMAL_ENTRY))] = str(QWEN_ENTRY)
        environment = dict(kwargs.get("env") or os.environ)
        scenario = command[command.index("--scenario") + 1]
        map_name = Path(scenario).name
        environment["QWEN_CHUNK_OVERRIDE_DIR"] = str(trace_root / map_name)
        environment["QWEN_CHUNK_ENDPOINT"] = endpoint
        environment["QWEN_CHUNK_HORIZON"] = str(horizon)
        kwargs["env"] = environment
    return original_popen(command, *args, **kwargs)


module.subprocess.Popen = qwen_popen
module.main()
if "--prepare-only" in sys.argv:
    raise SystemExit(0)

rows = []
for path in sorted(trace_root.rglob("trace-*.jsonl")):
    with path.open(encoding="utf-8") as stream:
        rows.extend(json.loads(line) for line in stream if line.strip())
sources = Counter(str(row["action_source"]) for row in rows)
actions = Counter(int(row["executed_action"]) for row in rows)
interrupts = Counter(
    str(row["interrupt_reason"])
    for row in rows
    if row.get("interrupt_reason") is not None
)
errors = [row for row in rows if row.get("error")]
chunk_lengths = Counter(
    str(row["chunk_id"])
    for row in rows
    if row.get("chunk_id") is not None
)
round_trips = [
    float(row["request_round_trip_ms"])
    for row in rows
    if float(row.get("request_round_trip_ms", 0.0)) > 0.0
]
forwards = [
    float(row["model_forward_ms"])
    for row in rows
    if float(row.get("model_forward_ms", 0.0)) > 0.0
]
ppo_calls = sum(bool(row.get("ppo_select_action_called")) for row in rows)
manifest = {
    "schema_version": "native-qwen-chunk-override-report-v1",
    "status": "complete" if rows and not ppo_calls else "failed",
    "experimental": True,
    "formal_release_claim_invalidated": True,
    "reason": "V12-R3 select_action was intentionally replaced by Qwen ACT chunks",
    "horizon": horizon,
    "rows": len(rows),
    "qwen_requests": sources["qwen_new_chunk"],
    "qwen_cached_actions": sources["qwen_cached_chunk"],
    "forced_mask_actions": sources["forced_mask"],
    "error_fallbacks": sources["deterministic_error_fallback"],
    "ppo_select_action_calls": ppo_calls,
    "action_sources": dict(sorted(sources.items())),
    "executed_action_counts": {str(action): actions[action] for action in range(3)},
    "interrupt_counts": dict(sorted(interrupts.items())),
    "mean_executed_chunk_length": statistics.fmean(chunk_lengths.values())
    if chunk_lengths
    else None,
    "mean_request_round_trip_ms": statistics.fmean(round_trips) if round_trips else None,
    "mean_model_forward_ms": statistics.fmean(forwards) if forwards else None,
    "errors": len(errors),
    "adapter_path": health.get("adapter_path"),
    "adapter_schema": health.get("adapter_schema"),
    "knowledge_sha256": health.get("knowledge_sha256"),
    "trace_root": str(trace_root),
    "scope": "experimental native takeover; held-out non-inferiority is not implied",
}
(out / "qwen_chunk_override_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
summary_path = out / "summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
summary["experimental_qwen_chunk_override"] = manifest
summary["limitation"] = (
    "Experimental Qwen motion takeover. Frozen release validation fields do not "
    "certify the replaced low-level policy."
)
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False))
