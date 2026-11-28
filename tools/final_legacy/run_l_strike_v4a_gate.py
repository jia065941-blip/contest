#!/usr/bin/env python3
"""Evaluate V4-A terminal precision on representative dark-strike failure maps."""

from __future__ import annotations

import argparse
import concurrent.futures
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MAPS = ("E03", "E05", "M05", "H01", "H05", "H08")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_map(root: Path, map_name: str, baseline_rows: dict) -> dict:
    folder = root / "maps" / map_name
    command = [
        sys.executable,
        "-B",
        str(ROOT / "tools/run_l_search_v1_gate.py"),
        "--map", map_name,
        "--gap-repair",
        "--strike-conversion",
        "--strike-v4-precision",
        "--attribution",
        "--out", str(folder),
        "--baseline-summary", str(root / "v3_baseline_summary.json"),
    ]
    process = subprocess.run(command, cwd=ROOT)
    if process.returncode:
        raise RuntimeError(f"{map_name} exited with {process.returncode}")
    status = load(folder / "status.json")
    evaluation = load(folder / "example_evaluation.json")
    attribution = load(folder / "attribution.json")
    adapter = load(folder / "cz_adapter_audit.json")
    shadow = load(folder / "l_search_audit/audit.json")
    if not status.get("strike_v4_precision_active"):
        raise RuntimeError(f"{map_name} did not activate V4 precision")
    dark = [row for row in attribution["objectives"] if int(row["type"]) == 9500]
    missed = [row for row in dark if not row["destroyed"]]
    causes = Counter(row["primary_cause"] for row in missed)
    v3 = baseline_rows[map_name]
    row = {
        "map": map_name,
        "artifact": str(folder),
        "score": float(evaluation["score"]["score"]),
        "v3_score": float(v3["score"]),
        "score_delta": float(evaluation["score"]["score"]) - float(v3["score"]),
        "dark_total": len(dark),
        "dark_discovered": int(shadow["legal_dark_tracks"]["unique_targets"]),
        "v3_dark_discovered": int(v3["dark_discovered"]),
        "dark_destroyed": sum(row["destroyed"] for row in dark),
        "v3_dark_destroyed": int(v3["dark_destroyed"]),
        "dark_destroy_delta": sum(row["destroyed"] for row in dark) - int(v3["dark_destroyed"]),
        "miss_causes": dict(causes),
        "missed_dark_targets": [
            {
                "target_id": int(item["id"]),
                "final_health": float(item["final_health"]),
                "assignment_count": int(item["assignment_count"]),
                "hit_count": len(item["hit_events"]),
                "intercepted_count": len(item["intercepted_assigned_unit_ids"]),
                "primary_cause": item["primary_cause"],
            }
            for item in missed
        ],
        "prior_dispatches": int(adapter["counts"].get("prior_dispatches", 0)),
        "v3_primary_assignments": int(adapter["counts"].get("l_strike_v3_primary_assignments", 0)),
        "v3_topup_assignments": int(adapter["counts"].get("l_strike_v3_topup_assignments", 0)),
        "precision_units": len(adapter["l_strike_v4_precision"]["events"]),
        "precision_steps": int(adapter["counts"].get("l_strike_v4_precision_steps", 0)),
        "precision_nonzero_overrides": int(
            adapter["counts"].get("l_strike_v4_precision_nonzero_overrides", 0)
        ),
        "elapsed_seconds": float(status["elapsed_seconds"]),
    }
    save(folder / "v4a_result.json", row)
    return row


def update_status(root, rows, running, failures, started):
    save(root / "status.json", {
        "status": "failed" if failures else "running" if running else "complete",
        "completed": len(rows),
        "total": len(MAPS),
        "completed_maps": sorted((row["map"] for row in rows), key=MAPS.index),
        "running": sorted(running, key=MAPS.index),
        "failures": failures,
        "elapsed_seconds": time.monotonic() - started,
        "updated_at_epoch": time.time(),
    })


def write_report(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# L Strike V4-A 末段精确打击机制门禁",
        "",
        f"- V3暗巢摧毁：{summary['v3_dark_destroyed']}/{summary['dark_total']}。",
        f"- V4-A暗巢摧毁：{summary['dark_destroyed']}/{summary['dark_total']}。",
        f"- 暗巢净变化：{summary['dark_destroy_delta']:+d}。",
        f"- 六图均分：V3 {summary['v3_mean_score']:.4f}，V4-A "
        f"{summary['mean_score']:.4f}，差值 {summary['mean_score_delta']:+.4f}。",
        "",
        "| 图 | 发现V3→V4 | 摧毁V3→V4 | 精确末段单位/覆盖步 | 分数V3→V4 | 暗巢失败主因 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        causes = ", ".join(f"{key}:{value}" for key, value in sorted(row["miss_causes"].items())) or "无"
        lines.append(
            f"| {row['map']} | {row['v3_dark_discovered']}→{row['dark_discovered']} | "
            f"{row['v3_dark_destroyed']}→{row['dark_destroyed']} | "
            f"{row['precision_units']}/{row['precision_steps']} | "
            f"{row['v3_score']:.4f}→{row['score']:.4f} | {causes} |"
        )
    lines.extend([
        "",
        "本门禁与V3历史单次运行比较；官方对象地址排序仍保留，同seed不是位级确定性复现。"
        "晋级前需要复验正向地图，并确认发现率和H/M公共目标没有系统性退化。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--v3-summary", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(MAPS):
        parser.error(f"--workers must be 1..{len(MAPS)}")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "maps").mkdir()
    baseline = load(args.v3_summary.resolve())
    baseline_rows = {row["map"]: row for row in baseline["rows"]}
    # The single-map gate consumes this frozen copy, so a later source-run edit
    # cannot change the comparison while the gate is running.
    save(root / "v3_baseline_summary.json", baseline)
    started = time.monotonic()
    save(root / "protocol.json", {
        "name": "l-strike-v4a-terminal-precision-gate",
        "maps": list(MAPS),
        "seed": 2,
        "workers": args.workers,
        "blue": "b0_fixed_ratio_random",
        "changes_from_v3": [
            "clear L vertical acceleration within 5 km of a legal dark target",
            "inflate prior travel distance by 1.3 and reserve 120 seconds",
            "apply the same conservative feasibility margin to V3 supplements",
        ],
        "unchanged": ["H/M", "CZ upper policy", "opening", "satellite", "V12-R3 outside terminal gate", "L search"],
        "v3_summary": str(args.v3_summary.resolve()),
        "source_sha256": {
            "policy": sha256(ROOT / "user_agents/cz_ppo/policy.py"),
            "strike_conversion": sha256(ROOT / "user_agents/cz_ppo/l_search/strike_conversion.py"),
            "single_map_runner": sha256(ROOT / "tools/run_l_search_v1_gate.py"),
            "gate_runner": sha256(Path(__file__)),
        },
    })
    rows, failures, running = [], {}, set(MAPS)
    update_status(root, rows, running, failures, started)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_map, root, name, baseline_rows): name for name in MAPS
        }
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            running.remove(name)
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[name] = repr(error)
            update_status(root, rows, running, failures, started)
    rows.sort(key=lambda row: MAPS.index(row["map"]))
    total = sum(row["dark_total"] for row in rows)
    summary = {
        "status": "complete" if len(rows) == len(MAPS) and not failures else "failed",
        "completed_maps": len(rows),
        "missing_maps": [name for name in MAPS if name not in {row['map'] for row in rows}],
        "failures": failures,
        "dark_total": total,
        "dark_discovered": sum(row["dark_discovered"] for row in rows),
        "v3_dark_discovered": sum(row["v3_dark_discovered"] for row in rows),
        "dark_destroyed": sum(row["dark_destroyed"] for row in rows),
        "v3_dark_destroyed": sum(row["v3_dark_destroyed"] for row in rows),
        "dark_destroy_delta": sum(row["dark_destroy_delta"] for row in rows),
        "mean_score": statistics.fmean(row["score"] for row in rows) if rows else None,
        "v3_mean_score": statistics.fmean(row["v3_score"] for row in rows) if rows else None,
        "mean_score_delta": statistics.fmean(row["score_delta"] for row in rows) if rows else None,
        "elapsed_seconds": time.monotonic() - started,
        "rows": rows,
    }
    save(root / "summary.json", summary)
    write_report(root / "REPORT_ZH.md", rows, summary)
    update_status(root, rows, running, failures, started)
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
