#!/usr/bin/env python3
"""Evaluate L Search V2 on all 20 maps and aggregate legal discovery evidence."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
MAPS = tuple(
    [f"E{index:02d}" for index in range(1, 7)]
    + [f"M{index:02d}" for index in range(1, 7)]
    + [f"H{index:02d}" for index in range(1, 9)]
)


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


def parse_reuse(values: list[str]) -> dict[str, Path]:
    result = {}
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"reuse must be MAP=PATH: {raw}")
        name, path = raw.split("=", 1)
        if name not in MAPS or name in result:
            raise ValueError(f"invalid or duplicate reuse map: {name}")
        result[name] = Path(path).resolve()
    return result


def summarize(map_name: str, folder: Path, baseline: dict, *, reused: bool) -> dict:
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    audit = json.loads((folder / "l_search_audit/audit.json").read_text(encoding="utf-8"))
    evaluation = json.loads((folder / "example_evaluation.json").read_text(encoding="utf-8"))
    adapter = json.loads((folder / "cz_adapter_audit.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete" or status.get("map") != map_name:
        raise RuntimeError(f"invalid terminal status for {map_name}: {status}")
    if not status.get("gap_repair_active") or status.get("lane_guard_active"):
        raise RuntimeError(f"invalid V2 switches for {map_name}: {status}")
    if audit["source"]["map"] != map_name or int(audit["source"]["seed"]) != 2:
        raise RuntimeError(f"shadow audit mismatch for {map_name}")
    dark = [
        row for row in evaluation["objectives"]
        if int(row["type"]) == 9500
    ]
    gap = adapter["l_search_v1_gap_repair"]
    metrics = gap["metrics"]
    discovered = int(audit["legal_dark_tracks"]["unique_targets"])
    total = len(dark)
    if discovered > total:
        raise RuntimeError(f"discovered dark count exceeds inventory on {map_name}")
    return {
        "map": map_name,
        "reused": bool(reused),
        "artifact": str(folder),
        "dark_total": total,
        "dark_discovered": discovered,
        "dark_three_ack_ready": int(audit["legal_dark_tracks"]["three_ack_ready_targets"]),
        "dark_destroyed": sum(float(row["final_health"]) <= 0.0 for row in dark),
        "search_rate": discovered / total if total else 1.0,
        "dark_destroy_rate": (
            sum(float(row["final_health"]) <= 0.0 for row in dark) / total
            if total else 1.0
        ),
        "coverage_fraction": float(audit["actual_coverage"]["coverage_fraction"]),
        "score": float(status["score"]),
        "baseline_score": float(baseline[map_name]),
        "score_delta": float(status["score"]) - float(baseline[map_name]),
        "gap_assignments": int(metrics["assignments"]),
        "gap_completed": int(metrics["completed"]),
        "gap_timed_out": int(metrics["timed_out"]),
        "elapsed_seconds": float(status["elapsed_seconds"]),
    }


def run_map(root: Path, map_name: str, baseline_path: Path, baseline: dict) -> dict:
    folder = root / "maps" / map_name
    command = [
        sys.executable,
        "-B",
        str(ROOT / "tools/run_l_search_v1_gate.py"),
        "--map",
        map_name,
        "--gap-repair",
        "--out",
        str(folder),
        "--baseline-summary",
        str(baseline_path),
    ]
    process = subprocess.run(command, cwd=ROOT)
    if process.returncode:
        raise RuntimeError(f"{map_name} exited with {process.returncode}")
    return summarize(map_name, folder, baseline, reused=False)


def write_markdown(path: Path, rows: list[dict], aggregate: dict) -> None:
    lines = [
        "# L Search V2 全20图评估",
        "",
        "## 汇总结论",
        "",
        f"- 暗巢合法发现：**{aggregate['dark_discovered']}/{aggregate['dark_total']} "
        f"({aggregate['search_rate']:.2%})**。",
        f"- 暗巢三机ACK：{aggregate['dark_three_ack_ready']}/{aggregate['dark_total']}。",
        f"- 暗巢摧毁：{aggregate['dark_destroyed']}/{aggregate['dark_total']} "
        f"({aggregate['dark_destroy_rate']:.2%})。",
        f"- 平均分：{aggregate['mean_score']:.4f}；冻结基线："
        f"{aggregate['baseline_mean_score']:.4f}；差值：{aggregate['mean_score_delta']:+.4f}。",
        f"- 100%发现地图：{aggregate['perfect_search_maps']}/{len(rows)}。",
        "",
        "E03、H05复用同一V2代码与相同协议下已经完成的正式结果；其余18图为本批次新运行。",
        "",
        "## 逐图结果",
        "",
        "| 图 | 发现 | 三机ACK | 摧毁 | 覆盖率 | 补洞完成/分配 | 分数 | 相对基线 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        marker = "*" if row["reused"] else ""
        lines.append(
            f"| {row['map']}{marker} | {row['dark_discovered']}/{row['dark_total']} | "
            f"{row['dark_three_ack_ready']}/{row['dark_total']} | "
            f"{row['dark_destroyed']}/{row['dark_total']} | "
            f"{row['coverage_fraction']:.2%} | "
            f"{row['gap_completed']}/{row['gap_assignments']} | "
            f"{row['score']:.4f} | {row['score_delta']:+.4f} |"
        )
    lines.extend([
        "",
        "`*` 表示复用本轮开始前已经完成、且代码和协议一致的正式V2结果。",
        "",
        "## 证据边界",
        "",
        "发现率来自L隔离公开观测生成的合法轨迹审计，不使用暗巢真值参与决策。"
        "覆盖率是网格证据，不能替代真实发现率；得分不等同于搜索率。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--reuse", action="append", default=[], metavar="MAP=PATH")
    args = parser.parse_args()
    if not 1 <= args.workers <= 20:
        parser.error("--workers must be 1..20")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "maps").mkdir()
    baseline_path = args.baseline_summary.resolve()
    baseline_summary = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline = {row["map"]: float(row["score"]) for row in baseline_summary["rows"]}
    reuse = parse_reuse(args.reuse)
    started = time.monotonic()
    protocol = {
        "name": "l-search-v2-all20-seed2",
        "maps": list(MAPS),
        "seed": 2,
        "blue": "b0_fixed_ratio_random",
        "red": "frozen CZ + V12-R3; only L Search V2 gap repair enabled",
        "workers": args.workers,
        "reused_artifacts": {name: str(path) for name, path in reuse.items()},
        "baseline_summary": str(baseline_path),
        "source_sha256": {
            "policy": sha256(ROOT / "user_agents/cz_ppo/policy.py"),
            "gap_repair": sha256(ROOT / "user_agents/cz_ppo/l_search/gap_repair.py"),
            "runner": sha256(Path(__file__)),
        },
    }
    save(root / "protocol.json", protocol)
    rows = []
    failures = {}
    for map_name, folder in reuse.items():
        rows.append(summarize(map_name, folder, baseline, reused=True))
    pending = [name for name in MAPS if name not in reuse]
    save(root / "status.json", {
        "status": "running",
        "completed": len(rows),
        "total": len(MAPS),
        "running": pending,
        "failures": failures,
    })
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_map, root, name, baseline_path, baseline): name
            for name in pending
        }
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[name] = repr(error)
            completed = {row["map"] for row in rows}
            save(root / "status.json", {
                "status": "failed" if failures else "running",
                "completed": len(rows),
                "total": len(MAPS),
                "running": [
                    item for item in pending
                    if item not in completed and item not in failures
                ],
                "failures": failures,
                "elapsed_seconds": time.monotonic() - started,
            })
    rows.sort(key=lambda row: MAPS.index(row["map"]))
    total_dark = sum(row["dark_total"] for row in rows)
    aggregate = {
        "status": "complete" if len(rows) == len(MAPS) and not failures else "failed",
        "completed_maps": len(rows),
        "missing_maps": [name for name in MAPS if name not in {row["map"] for row in rows}],
        "failures": failures,
        "dark_total": total_dark,
        "dark_discovered": sum(row["dark_discovered"] for row in rows),
        "dark_three_ack_ready": sum(row["dark_three_ack_ready"] for row in rows),
        "dark_destroyed": sum(row["dark_destroyed"] for row in rows),
        "search_rate": sum(row["dark_discovered"] for row in rows) / total_dark,
        "dark_destroy_rate": sum(row["dark_destroyed"] for row in rows) / total_dark,
        "mean_score": statistics.fmean(row["score"] for row in rows),
        "baseline_mean_score": statistics.fmean(row["baseline_score"] for row in rows),
        "mean_score_delta": statistics.fmean(row["score_delta"] for row in rows),
        "perfect_search_maps": sum(row["dark_discovered"] == row["dark_total"] for row in rows),
        "elapsed_seconds": time.monotonic() - started,
        "rows": rows,
    }
    save(root / "summary.json", aggregate)
    write_markdown(root / "COMPARISON.md", rows, aggregate)
    save(root / "status.json", {
        "status": aggregate["status"],
        "completed": len(rows),
        "total": len(MAPS),
        "running": [],
        "failures": failures,
        "elapsed_seconds": time.monotonic() - started,
    })
    return 0 if aggregate["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
