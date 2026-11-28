#!/usr/bin/env python3
"""Recover J4.1 all-20 aggregation from completed per-map artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from run_l_search_v5j3_all20 import (
    MAPS,
    historical_v3,
    load,
    save,
    summarize_map,
    write_report,
)


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    value.update(path.read_bytes())
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    protocol = load(root / "protocol.json")
    if protocol.get("version") != "V5-J41":
        raise RuntimeError("finalizer requires a V5-J41 protocol")

    snapshot_errors = {}
    for name, expected in protocol["source_sha256"].items():
        path = root / "source_snapshot" / name
        if not path.is_file():
            snapshot_errors[name] = "missing"
        elif digest(path) != expected:
            snapshot_errors[name] = "hash_mismatch"
    if snapshot_errors:
        raise RuntimeError(f"frozen source snapshot mismatch: {snapshot_errors}")

    baseline, references = historical_v3()
    rows, failures = [], {}
    for map_name in MAPS:
        try:
            rows.append(summarize_map(
                root / "maps" / map_name,
                map_name,
                references[map_name],
                "j41",
            ))
        except BaseException as error:
            failures[map_name] = repr(error)
    rows.sort(key=lambda row: MAPS.index(row["map"]))
    dark_total = sum(row["dark_total"] for row in rows)
    discovered = sum(row["dark_discovered"] for row in rows)
    destroyed = sum(row["dark_destroyed"] for row in rows)
    summary = {
        "status": "failed" if failures else "complete",
        "completed_maps": len(rows),
        "failures": failures,
        "rows": rows,
        "dark_total": dark_total,
        "dark_discovered": discovered,
        "dark_destroyed": destroyed,
        "dark_discovery_rate": discovered / dark_total if dark_total else None,
        "dark_destroy_rate": destroyed / dark_total if dark_total else None,
        "destroyed_per_discovered": destroyed / discovered if discovered else None,
        "mean_score": statistics.fmean(row["score"] for row in rows) if rows else None,
        "baseline_mean_score": float(baseline["mean_score"]),
        "mean_score_delta": statistics.fmean(row["score_delta"] for row in rows) if rows else None,
        "mean_dark_score_delta": statistics.fmean(
            row["dark_score_delta"] for row in rows
        ) if rows else None,
        "recovery_assignments": sum(row["recovery_assignments"] for row in rows),
        "all_l_total": sum(row["all_l_total"] for row in rows),
        "all_l_intercepted": sum(row["all_l_intercepted"] for row in rows),
        "dark_assigned_l_total": sum(row["dark_assigned_l_total"] for row in rows),
        "dark_assigned_l_intercepted": sum(
            row["dark_assigned_l_intercepted"] for row in rows
        ),
        "elapsed_seconds": float(load(root / "status.json").get("elapsed_seconds", 0.0)),
    }
    summary["all_l_interception_rate"] = (
        summary["all_l_intercepted"] / summary["all_l_total"]
        if summary["all_l_total"] else None
    )
    summary["dark_assigned_l_interception_rate"] = (
        summary["dark_assigned_l_intercepted"] / summary["dark_assigned_l_total"]
        if summary["dark_assigned_l_total"] else None
    )
    save(root / "summary.json", summary)
    write_report(root / "REPORT_ZH.md", rows, summary, "j41")
    save(root / "finalization_recovery.json", {
        "status": summary["status"],
        "reason": "aggregator expected search_v5_joint_j41_active instead of v41",
        "simulation_rerun": False,
        "per_map_terminal_artifacts_reused": len(rows),
        "frozen_snapshot_verified": not snapshot_errors,
        "finalizer_sha256": digest(Path(__file__)),
        "completed_at_epoch": time.time(),
        "failures": failures,
    })
    save(root / "status.json", {
        "status": summary["status"],
        "completed": len(rows),
        "total": len(MAPS),
        "pending": [],
        "failures": failures,
        "elapsed_seconds": summary["elapsed_seconds"],
        "aggregation_recovered_without_rerun": True,
        "updated_at_epoch": time.time(),
    })
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
