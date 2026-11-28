#!/usr/bin/env python3
"""Run L Strike V3 on all 20 maps with full post-hoc loss attribution."""

from __future__ import annotations

import argparse
import concurrent.futures
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[1]
MAPS = tuple(
    [f"E{index:02d}" for index in range(1, 7)]
    + [f"M{index:02d}" for index in range(1, 7)]
    + [f"H{index:02d}" for index in range(1, 9)]
)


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


def objective_counts(evaluation: dict) -> dict:
    result = {}
    for entity_type, name in ((9400, "mother"), (9600, "sentinel"), (9500, "dark")):
        rows = [row for row in evaluation["objectives"] if int(row["type"]) == entity_type]
        result[name] = {
            "total": len(rows),
            "destroyed": sum(float(row["final_health"]) <= 0.0 for row in rows),
        }
    return result


def merge_target_audit(folder: Path, map_name: str) -> dict:
    shadow = load(folder / "l_search_audit/audit.json")
    adapter = load(folder / "cz_adapter_audit.json")
    attribution = load(folder / "attribution.json")
    legal = shadow["legal_dark_tracks"]
    discoveries = legal["discoveries"]
    ack_delays = legal["three_ack_delay_steps"]
    strike = adapter["l_strike_v3"]

    v3_events = defaultdict(list)
    for event in strike.get("events", []):
        v3_events[int(event["target_id"])].append(event)
    prior_events = defaultdict(list)
    for event in strike.get("prior_handoff_events", []):
        if event.get("event") == "hidden_handoff":
            prior_events[int(event["target_id"])].append(event)

    carried_assignments = defaultdict(set)
    carried_dispatches = defaultdict(set)
    for group in strike.get("groups", {}).values():
        for raw_target_id, row in group.get("targets", {}).items():
            target_id = int(raw_target_id)
            carried_assignments[target_id].update(str(key) for key in row.get("assigned_keys", []))
            carried_dispatches[target_id].update(
                (int(item["step"]), str(item["unit_key"]), str(item["wave"]))
                for item in row.get("dispatches", [])
            )

    targets = []
    for row in attribution["objectives"]:
        if int(row["type"]) != 9500:
            continue
        target_id = int(row["id"])
        discovery = discoveries.get(str(target_id), discoveries.get(target_id))
        v3 = sorted(v3_events[target_id], key=lambda item: (item["step"], item["unit_key"]))
        prior = sorted(prior_events[target_id], key=lambda item: item["step"])
        targets.append({
            "map": map_name,
            "target_id": target_id,
            "destroyed": bool(row["destroyed"]),
            "initial_health": float(row["initial_health"]),
            "final_health": float(row["final_health"]),
            "destroyed_step": next(
                (int(item["step"]) for item in row["health_changes"] if float(item["after"]) <= 0.0),
                None,
            ),
            "legal_l_discovered": discovery is not None,
            "legal_l_first_seen_step": None if discovery is None else int(discovery["first_seen_step"]),
            "legal_l_observer_id": None if discovery is None else int(discovery["observer_id"]),
            "three_ack_ready": str(target_id) in ack_delays or target_id in ack_delays,
            "three_ack_delay_steps": ack_delays.get(str(target_id), ack_delays.get(target_id)),
            "attribution_discovered_step": row["discovered_step"],
            "assignment_count": int(row["assignment_count"]),
            "assigned_unit_ids": row["assigned_unit_ids"],
            "prior_handoff_event_count": len(prior),
            "prior_receiver_count": len({key for item in prior for key in item.get("receivers", [])}),
            "prior_handoff_events": prior,
            "v3_primary_count": sum(item["wave"] == "primary" for item in v3),
            "v3_topup_count": sum(item["wave"] == "topup" for item in v3),
            "v3_events": v3,
            "carried_known_assignment_count": len(carried_assignments[target_id]),
            "carried_dispatch_records": [list(item) for item in sorted(carried_dispatches[target_id])],
            "hit_count": len(row["hit_events"]),
            "hit_events": row["hit_events"],
            "damage_delivered": float(row["damage_delivered"]),
            "intercepted_assigned_unit_ids": row["intercepted_assigned_unit_ids"],
            "arrived_within_100m_unit_ids": row["arrived_within_100m_unit_ids"],
            "minimum_distance_by_assigned_unit": {
                str(unit_id): next(
                    unit["minimum_distance_by_target"].get(str(target_id))
                    for unit in attribution["units"] if int(unit["id"]) == int(unit_id)
                )
                for unit_id in row["assigned_unit_ids"]
            },
            "primary_cause": row["primary_cause"],
            "contributing_causes": row["contributing_causes"],
            "boundary_clamp": row["boundary_clamp"],
        })
    payload = {
        "status": "complete",
        "map": map_name,
        "truth_scope": attribution["truth_scope"],
        "dark_target_count": len(targets),
        "dark_destroyed": sum(row["destroyed"] for row in targets),
        "dark_targets": targets,
    }
    save(folder / "dark_strike_audit.json", payload)
    return payload


def run_map(root: Path, map_name: str, baseline: dict) -> dict:
    folder = root / "maps" / map_name
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "agent": str(ROOT / "user_agents/cz_ppo/__init__.py"),
        "scenario": str(ROOT / "scenarios" / f"{map_name}.json"),
        "seed": 2,
        "blue_mode": str(ROOT / "blue_defense/immediate/b0_fixed_ratio_random.py"),
        "render_mode": "none",
        "output_dir": str(folder),
        "logging": {
            "enabled": False,
            "state_interval_steps": 100,
            "events": False,
            "actions": False,
            "example_evaluation": True,
            "attribution_evaluation": True,
        },
    }
    (folder / "run.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    environment = dict(**__import__("os").environ)
    environment.update({
        "CZ_MAP": map_name,
        "CZ_OUTPUT_DIR": str(folder),
        "CZ_L_SEARCH_SHADOW": "1",
        "CZ_L_SEARCH_V1_ACTIVE": "0",
        "CZ_L_SEARCH_V1_LANE_GUARD": "0",
        "CZ_L_SEARCH_V1_GAP_REPAIR": "1",
        "CZ_L_STRIKE_V3": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    })
    started = time.monotonic()
    with (folder / "console.log").open("wb") as stream:
        process = subprocess.run(
            [sys.executable, "-B", str(ROOT / "main.py"), "--config", str(folder / "run.yaml")],
            cwd=ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError(f"{map_name} exited with {process.returncode}; see console.log")
    subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "tools/audit_l_search_shadow.py"),
            str(folder / "l_search_shadow.jsonl.gz"), str(folder / "l_search_audit"),
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )
    required = (
        "example_evaluation.json", "attribution.json", "cz_adapter_audit.json",
        "l_search_audit/audit.json",
    )
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"{map_name} missing terminal artifacts: {missing}")
    evaluation = load(folder / "example_evaluation.json")
    adapter = load(folder / "cz_adapter_audit.json")
    shadow = load(folder / "l_search_audit/audit.json")
    attribution = load(folder / "attribution.json")
    if not adapter["l_strike_v3"]["enabled"] or attribution["status"] != "complete":
        raise RuntimeError(f"{map_name} V3 or attribution audit is incomplete")
    target_audit = merge_target_audit(folder, map_name)
    counts = objective_counts(evaluation)
    result = {
        "map": map_name,
        "artifact": str(folder),
        "score": float(evaluation["score"]["score"]),
        "baseline_score": float(baseline[map_name]),
        "score_delta": float(evaluation["score"]["score"]) - float(baseline[map_name]),
        "steps": int(evaluation["steps_executed"]),
        "termination": evaluation["termination_reason"],
        "objectives": counts,
        "dark_discovered": int(shadow["legal_dark_tracks"]["unique_targets"]),
        "dark_three_ack_ready": int(shadow["legal_dark_tracks"]["three_ack_ready_targets"]),
        "dark_destroyed": int(target_audit["dark_destroyed"]),
        "coverage_fraction": float(shadow["actual_coverage"]["coverage_fraction"]),
        "prior_dispatches": int(adapter["counts"].get("prior_dispatches", 0)),
        "v3_primary_assignments": int(adapter["counts"].get("l_strike_v3_primary_assignments", 0)),
        "v3_topup_assignments": int(adapter["counts"].get("l_strike_v3_topup_assignments", 0)),
        "gap_assignments": int(adapter["l_search_v1_gap_repair"]["metrics"]["assignments"]),
        "loss_causes": attribution["summary"]["missed_primary_causes"],
        "elapsed_seconds": time.monotonic() - started,
    }
    save(folder / "result.json", result)
    return result


def write_report(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# L Strike V3 全20图评估",
        "",
        "## 汇总",
        "",
        f"- 暗巢合法发现：{summary['dark_discovered']}/{summary['dark_total']} "
        f"({summary['dark_discovery_rate']:.2%})。",
        f"- 暗巢三机ACK：{summary['dark_three_ack_ready']}/{summary['dark_total']}。",
        f"- 暗巢摧毁：**{summary['dark_destroyed']}/{summary['dark_total']} "
        f"({summary['dark_destroy_rate']:.2%})**。",
        f"- 已发现暗巢摧毁转化率：{summary['destroyed_per_discovered']:.2%}。",
        f"- 二十图均分：{summary['mean_score']:.4f}；V2基线："
        f"{summary['baseline_mean_score']:.4f}；差值：{summary['mean_score_delta']:+.4f}。",
        "",
        "## 逐图",
        "",
        "| 图 | 发现 | ACK | 摧毁 | prior/V3首波/补派 | 母/哨/暗摧毁 | 分数 | 对V2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        objectives = row["objectives"]
        lines.append(
            f"| {row['map']} | {row['dark_discovered']}/{objectives['dark']['total']} | "
            f"{row['dark_three_ack_ready']}/{objectives['dark']['total']} | "
            f"{row['dark_destroyed']}/{objectives['dark']['total']} | "
            f"{row['prior_dispatches']}/{row['v3_primary_assignments']}/{row['v3_topup_assignments']} | "
            f"{objectives['mother']['destroyed']}/{objectives['sentinel']['destroyed']}/"
            f"{objectives['dark']['destroyed']} | {row['score']:.4f} | {row['score_delta']:+.4f} |"
        )
    lines.extend([
        "",
        "## 审计边界",
        "",
        "运行期策略只读取合法局部观测；`attribution.json` 与 `dark_strike_audit.json` "
        "由仿真外侧只读评估器在赛后生成，包含引擎真值，仅用于归因且未回灌动作。"
        "官方对象地址排序仍保留，同seed不是位级确定性复现。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_status(root, rows, running, failures, started):
    completed = {row["map"] for row in rows}
    save(root / "status.json", {
        "status": "failed" if failures else "running" if running or len(completed) < len(MAPS) else "complete",
        "completed": len(rows),
        "total": len(MAPS),
        "completed_maps": sorted(completed, key=MAPS.index),
        "running": sorted(running, key=MAPS.index),
        "failures": failures,
        "elapsed_seconds": time.monotonic() - started,
        "updated_at_epoch": time.time(),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 20:
        parser.error("--workers must be 1..20")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "maps").mkdir()
    baseline_path = args.baseline_summary.resolve()
    baseline_summary = load(baseline_path)
    baseline = {row["map"]: float(row["score"]) for row in baseline_summary["rows"]}
    started = time.monotonic()
    save(root / "protocol.json", {
        "name": "l-strike-v3-all20-seed2-full-attribution",
        "maps": list(MAPS),
        "seed": 2,
        "blue": "b0_fixed_ratio_random",
        "red": "frozen CZ + V12-R3 + L Search V2 gap repair + L Strike V3",
        "workers": args.workers,
        "fresh_runs": list(MAPS),
        "reused_artifacts": {},
        "baseline_summary": str(baseline_path),
        "official_object_address_order_retained": True,
        "runtime_truth_feedback": False,
        "posthoc_attribution_truth": True,
        "source_sha256": {
            "policy": sha256(ROOT / "user_agents/cz_ppo/policy.py"),
            "strike_conversion": sha256(ROOT / "user_agents/cz_ppo/l_search/strike_conversion.py"),
            "gap_repair": sha256(ROOT / "user_agents/cz_ppo/l_search/gap_repair.py"),
            "attribution": sha256(ROOT / "evaluation/attribution.py"),
            "shadow_audit": sha256(ROOT / "tools/audit_l_search_shadow.py"),
            "runner": sha256(Path(__file__)),
        },
    })
    rows, failures, running = [], {}, set(MAPS)
    update_status(root, rows, running, failures, started)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_map, root, name, baseline): name for name in MAPS}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            running.remove(name)
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[name] = repr(error)
            update_status(root, rows, running, failures, started)
    rows.sort(key=lambda row: MAPS.index(row["map"]))
    total_dark = sum(row["objectives"]["dark"]["total"] for row in rows)
    discovered = sum(row["dark_discovered"] for row in rows)
    destroyed = sum(row["dark_destroyed"] for row in rows)
    summary = {
        "status": "complete" if len(rows) == len(MAPS) and not failures else "failed",
        "completed_maps": len(rows),
        "missing_maps": [name for name in MAPS if name not in {row['map'] for row in rows}],
        "failures": failures,
        "dark_total": total_dark,
        "dark_discovered": discovered,
        "dark_three_ack_ready": sum(row["dark_three_ack_ready"] for row in rows),
        "dark_destroyed": destroyed,
        "dark_discovery_rate": discovered / total_dark if total_dark else 1.0,
        "dark_destroy_rate": destroyed / total_dark if total_dark else 1.0,
        "destroyed_per_discovered": destroyed / discovered if discovered else 0.0,
        "mean_score": statistics.fmean(row["score"] for row in rows) if rows else None,
        "baseline_mean_score": statistics.fmean(row["baseline_score"] for row in rows) if rows else None,
        "mean_score_delta": statistics.fmean(row["score_delta"] for row in rows) if rows else None,
        "full_score_maps": [row["map"] for row in rows if abs(row["score"] - 100.0) < 1e-10],
        "elapsed_seconds": time.monotonic() - started,
        "rows": rows,
    }
    save(root / "summary.json", summary)
    write_report(root / "REPORT_ZH.md", rows, summary)
    if summary["status"] == "complete":
        subprocess.run(
            [
                sys.executable, "-B", str(ROOT / "tools/summarize_attribution.py"),
                str(root), "--baseline", str(baseline_path),
            ],
            cwd=ROOT,
            check=True,
        )
    update_status(root, rows, running, failures, started)
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
