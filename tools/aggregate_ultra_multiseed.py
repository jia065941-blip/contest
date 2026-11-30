"""Continuously aggregate independent ultra matrix runs into one audit bundle."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path


TERMINAL = {"complete", "failed", "smoke_failed"}


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def adapter_release_count(artifact: str) -> int:
    path = Path(artifact) / "cz_adapter_audit.json"
    if not path.exists():
        return 0
    return len(load(path).get("l_phase_v2f", {}).get("events", []))


def snapshot(run_dirs: list[Path]) -> dict:
    runs = []
    completed_rows = []
    for run_dir in run_dirs:
        status_path = run_dir / "status.json"
        if not status_path.exists():
            runs.append({"path": str(run_dir), "status": "not_started"})
            continue
        status = load(status_path)
        seed = status.get("seed")
        rows = status.get("rows", [])
        runs.append({
            "path": str(run_dir),
            "seed": seed,
            "status": status.get("status"),
            "completed": status.get("completed", 0),
            "failed": status.get("failed", 0),
            "total": status.get("total", 0),
            "mean_score_completed": status.get("mean_score_completed"),
            "active": status.get("active", {}),
        })
        for row in rows:
            if row.get("status") != "complete":
                continue
            copied = dict(row)
            copied["seed"] = seed
            copied["v2f_commitment_releases"] = adapter_release_count(row["artifact"])
            completed_rows.append(copied)

    scores = [float(row["score"]) for row in completed_rows]
    by_map = defaultdict(list)
    for row in completed_rows:
        by_map[row["map"]].append(row)
    per_map = {}
    for map_name, rows in sorted(by_map.items()):
        values = [float(row["score"]) for row in rows]
        per_map[map_name] = {
            "completed_seeds": len(rows),
            "mean_score": statistics.fmean(values),
            "population_std": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "minimum_score": min(values),
            "maximum_score": max(values),
            "dark_total": sum(row["objectives"]["dark"]["total"] for row in rows),
            "dark_discovered": sum(row["objectives"]["dark"]["discovered"] for row in rows),
            "dark_destroyed": sum(row["objectives"]["dark"]["destroyed"] for row in rows),
            "v2f_commitment_releases": sum(row["v2f_commitment_releases"] for row in rows),
            "scores_by_seed": {
                str(row["seed"]): row["score"] for row in sorted(rows, key=lambda r: r["seed"])
            },
        }
    expected = sum(int(row.get("total", 0)) for row in runs)
    failed = sum(int(row.get("failed", 0)) for row in runs)
    all_terminal = bool(runs) and all(row.get("status") in TERMINAL for row in runs)
    overall_status = (
        "failed" if all_terminal and failed
        else "complete" if all_terminal and len(completed_rows) == expected
        else "running"
    )
    dark_total = sum(row["objectives"]["dark"]["total"] for row in completed_rows)
    dark_discovered = sum(row["objectives"]["dark"]["discovered"] for row in completed_rows)
    dark_destroyed = sum(row["objectives"]["dark"]["destroyed"] for row in completed_rows)
    return {
        "status": overall_status,
        "variant": "j431_l_phase_v2f",
        "maps": [f"E{i:02}" for i in range(1, 7)] + [f"M{i:02}" for i in range(1, 7)],
        "seeds": sorted(row["seed"] for row in runs if row.get("seed") is not None),
        "expected_games": expected,
        "completed_games": len(completed_rows),
        "failed_games": failed,
        "mean_score_completed": statistics.fmean(scores) if scores else None,
        "population_std_completed": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "dark": {
            "total": dark_total,
            "discovered": dark_discovered,
            "destroyed": dark_destroyed,
            "discovery_rate": dark_discovered / dark_total if dark_total else None,
            "conversion_rate_of_discovered": (
                dark_destroyed / dark_discovered if dark_discovered else None
            ),
        },
        "v2f_commitment_releases": sum(
            row["v2f_commitment_releases"] for row in completed_rows
        ),
        "runs": runs,
        "per_map": per_map,
        "updated_at_epoch": time.time(),
    }


def report(payload: dict) -> str:
    dark = payload["dark"]
    mean = payload["mean_score_completed"]
    std = payload["population_std_completed"]
    lines = [
        "# J4.3.1 L Phase V2F：E/M 12图 × 5 Seed评估",
        "",
        f"- 状态：`{payload['status']}`",
        f"- 完成：{payload['completed_games']}/{payload['expected_games']}，失败：{payload['failed_games']}",
        f"- 已完成局均分：{mean:.6f}" if mean is not None else "- 已完成局均分：暂无",
        f"- 已完成局总体标准差：{std:.6f}",
        f"- 暗巢发现/总数：{dark['discovered']}/{dark['total']}",
        f"- 暗巢摧毁/已发现：{dark['destroyed']}/{dark['discovered']}",
        f"- V2F无效承诺释放次数：{payload['v2f_commitment_releases']}",
        "",
        "## 分图统计",
        "",
        "| 地图 | Seed数 | 均分 | 标准差 | 最低 | 最高 | 暗巢发现 | 暗巢摧毁 | V2F释放 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in payload["per_map"].items():
        lines.append(
            f"| {name} | {row['completed_seeds']} | {row['mean_score']:.4f} | "
            f"{row['population_std']:.4f} | {row['minimum_score']:.4f} | "
            f"{row['maximum_score']:.4f} | {row['dark_discovered']}/{row['dark_total']} | "
            f"{row['dark_destroyed']}/{row['dark_discovered']} | "
            f"{row['v2f_commitment_releases']} |"
        )
    lines.extend([
        "",
        "说明：报告只聚合已完整退出且通过归因检查的对局；运行中数值不是最终结论。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    while True:
        payload = snapshot([path.resolve() for path in args.runs])
        save(args.out / "status.json", payload)
        (args.out / "REPORT_ZH.md").write_text(report(payload))
        if payload["status"] in {"complete", "failed"}:
            return int(payload["status"] != "complete")
        time.sleep(max(5, min(60, args.poll_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
