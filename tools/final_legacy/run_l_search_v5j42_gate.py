#!/usr/bin/env python3
"""Run a fresh parallel J4.2 H-map gate with auditable status files."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import time

from run_l_search_v5j3_all20 import historical_v3, run_map, save


DEFAULT_MAPS = ("H07", "H08")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--maps", nargs="+", default=list(DEFAULT_MAPS))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if any(not name.startswith("H") for name in args.maps):
        parser.error("J4.2 gate accepts H maps only")
    if not 1 <= args.workers <= len(args.maps):
        parser.error("--workers must be between 1 and the map count")

    _, references = historical_v3()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    save(root / "protocol.json", {
        "version": "V5-J4.2-H-gate",
        "seed": 2,
        "maps": list(args.maps),
        "workers": args.workers,
        "fresh_runs": len(args.maps),
        "official_object_address_order_retained": True,
        "runtime_truth_feedback": False,
        "posthoc_attribution_truth": True,
        "contract": {
            "base": "J4.1",
            "scope": "H only",
            "attack_reserve": 2,
            "recovery": "one wave, at most two L, <=10 km, after two-hit ETA",
            "activity": "current legal component reports only",
            "heading": "soft ranking only; no hard heading gate",
        },
    })

    pending = list(args.maps)
    rows: list[dict] = []
    failures: dict[str, str] = {}
    started = time.monotonic()

    def publish() -> None:
        save(root / "status.json", {
            "status": "running" if pending else "failed" if failures else "complete",
            "completed": len(rows),
            "total": len(args.maps),
            "pending": list(pending),
            "failures": failures,
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_epoch": time.time(),
        })
        save(root / "partial_results.json", sorted(rows, key=lambda row: args.maps.index(row["map"])))

    publish()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_map, root, name, references[name], "j42"): name
            for name in args.maps
        }
        for future in as_completed(futures):
            name = futures[future]
            pending.remove(name)
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[name] = repr(error)
            publish()

    rows.sort(key=lambda row: args.maps.index(row["map"]))
    summary = {
        "status": "failed" if failures else "complete",
        "completed_maps": len(rows),
        "failures": failures,
        "rows": rows,
        "mean_score": statistics.fmean(row["score"] for row in rows) if rows else None,
        "dark_total": sum(row["dark_total"] for row in rows),
        "dark_discovered": sum(row["dark_discovered"] for row in rows),
        "dark_destroyed": sum(row["dark_destroyed"] for row in rows),
        "recovery_assignments": sum(row["recovery_assignments"] for row in rows),
        "elapsed_seconds": time.monotonic() - started,
    }
    save(root / "summary.json", summary)
    publish()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
