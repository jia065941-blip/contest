"""Recover and audit an experimental Qwen native run from its sealed archive.

The frozen release evaluator intentionally remains unchanged.  This utility is
for experimental low-level-policy takeovers where an otherwise valid run was
rejected by the release's exact cross-file float comparison.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile
import tempfile


REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "releases" / "merged_hp_seed2_20261101"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = archive.getmembers()
    for member in members:
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts or not member.isfile():
            raise ValueError(f"unsafe or non-file archive member: {member.name}")
    return members


def _load_release_evaluator():
    sys.path.insert(0, str(RELEASE))
    spec = importlib.util.spec_from_file_location(
        "frozen_release_evaluate_qwen_audit", RELEASE / "evaluate.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _trace_metrics(trace_root: Path) -> dict:
    sources: Counter[str] = Counter()
    actions: Counter[int] = Counter()
    interrupts: Counter[str] = Counter()
    chunk_lengths: Counter[str] = Counter()
    round_trips: list[float] = []
    forwards: list[float] = []
    rows = errors = ppo_calls = 0
    arms: Counter[str] = Counter()
    for path in sorted(trace_root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                sources[str(row["action_source"])] += 1
                actions[int(row["executed_action"])] += 1
                arms[str(row.get("arm", "unknown"))] += 1
                if row.get("interrupt_reason") is not None:
                    interrupts[str(row["interrupt_reason"])] += 1
                if row.get("chunk_id") is not None:
                    chunk_lengths[str(row["chunk_id"])] += 1
                if row.get("error"):
                    errors += 1
                ppo_calls += int(bool(row.get("ppo_select_action_called")))
                round_trip = float(row.get("request_round_trip_ms", 0.0))
                forward = float(row.get("model_forward_ms", 0.0))
                if round_trip > 0.0:
                    round_trips.append(round_trip)
                if forward > 0.0:
                    forwards.append(forward)
    return {
        "rows": rows,
        "arms": dict(sorted(arms.items())),
        "qwen_requests": sources["qwen_new_chunk"],
        "qwen_cached_actions": sources["qwen_cached_chunk"],
        "forced_mask_actions": sources["forced_mask"],
        "error_fallbacks": sources["deterministic_error_fallback"],
        "ppo_select_action_calls": ppo_calls,
        "action_sources": dict(sorted(sources.items())),
        "executed_action_counts": {str(action): actions[action] for action in range(3)},
        "interrupt_counts": dict(sorted(interrupts.items())),
        "mean_executed_chunk_length": (
            statistics.fmean(chunk_lengths.values()) if chunk_lengths else None
        ),
        "mean_request_round_trip_ms": (
            statistics.fmean(round_trips) if round_trips else None
        ),
        "mean_model_forward_ms": statistics.fmean(forwards) if forwards else None,
        "errors": errors,
    }


def audit(
    failure_path: Path,
    archive_path: Path,
    trace_root: Path,
    baseline_path: Path,
    adapter_manifest_path: Path,
    score_abs_tol: float = 1e-12,
) -> dict:
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    expected_archive = failure["archive"]
    actual_archive_sha = _sha256(archive_path)
    if actual_archive_sha != expected_archive["sha256"]:
        raise ValueError("archive SHA-256 differs from the sealed failure record")

    evaluator = _load_release_evaluator()
    with tempfile.TemporaryDirectory(prefix="qwen-native-audit-") as temporary:
        root = Path(temporary)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive)
            actual_files = {}
            for member in members:
                payload = archive.extractfile(member).read()
                actual_files[member.name] = hashlib.sha256(payload).hexdigest()
                destination = root / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
        if actual_files != expected_archive["files"]:
            raise ValueError("archive member inventory or hashes differ from failure record")

        comparison = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
        if comparison.get("status") != "complete" or not comparison.get("event_triggered"):
            raise ValueError("expected a complete two-branch matched comparison")
        import matched

        audit_errors = matched.validate_audits(
            comparison["snapshot"], comparison["branches"], evaluator.ARMS
        )
        if audit_errors:
            raise ValueError(f"matched branch audit failed: {audit_errors}")

        policies = {}
        score_deltas = {}
        for arm in evaluator.ARMS:
            result = evaluator.validate(root / "branches" / arm, arm, comparison["event"])
            branch = comparison["branches"][arm]
            delta = float(result["score"]) - float(branch["final_score"])
            if not math.isclose(
                float(result["score"]),
                float(branch["final_score"]),
                rel_tol=0.0,
                abs_tol=score_abs_tol,
            ):
                raise ValueError(f"{arm} cross-file score mismatch: {delta}")
            if result["steps"] != branch["steps"]:
                raise ValueError(f"{arm} cross-file step mismatch")
            if result["termination"] != branch["termination"]:
                raise ValueError(f"{arm} cross-file termination mismatch")
            policies[arm] = result
            score_deltas[arm] = delta

    traces = _trace_metrics(trace_root)
    if not traces["rows"]:
        raise ValueError("no Qwen takeover trace rows")
    if traces["ppo_select_action_calls"] or traces["errors"]:
        raise ValueError("takeover trace contains PPO calls or inference errors")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    adapter_manifest = json.loads(adapter_manifest_path.read_text(encoding="utf-8"))
    comparisons = {}
    for arm in evaluator.ARMS:
        baseline_score = float(baseline["policies"][arm]["score"])
        qwen_score = float(policies[arm]["score"])
        comparisons[arm] = {
            "ppo_score": baseline_score,
            "qwen_score": qwen_score,
            "qwen_minus_ppo": qwen_score - baseline_score,
        }

    return {
        "schema_version": "native-qwen-chunk-recovered-audit-v1",
        "status": "complete_experimental",
        "experimental": True,
        "formal_release_claim_invalidated": True,
        "reason": "V12-R3 select_action was intentionally replaced by Qwen ACT chunks",
        "map": baseline["map"],
        "seed": baseline["seed"],
        "horizon": int(adapter_manifest["horizon"]),
        "archive": {
            "path": str(archive_path),
            "sha256": actual_archive_sha,
            "members": len(expected_archive["files"]),
            "all_member_hashes_verified": True,
            "native_exit_code": failure.get("native_exit_code"),
        },
        "frozen_validation": {
            "policies": policies,
            "cross_file_score_deltas": score_deltas,
            "score_abs_tolerance": score_abs_tol,
            "known_rejection": "exact float equality in frozen collect()",
        },
        "takeover_trace": traces,
        "ppo_baseline_comparison": comparisons,
        "adapter": {
            "path": str(adapter_manifest_path.parent / "adapter"),
            "schema_version": adapter_manifest["schema_version"],
            "teacher_model_sha256": adapter_manifest["teacher_model_sha256"],
            "manifest_sha256": _sha256(adapter_manifest_path),
        },
        "scope": (
            "experimental native takeover only; the original frozen release evaluator "
            "and its failed status remain unchanged"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failure", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--adapter-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-abs-tol", type=float, default=1e-12)
    args = parser.parse_args()
    result = audit(
        args.failure,
        args.archive,
        args.trace_root,
        args.baseline,
        args.adapter_manifest,
        args.score_abs_tol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
