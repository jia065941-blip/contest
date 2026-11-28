#!/usr/bin/env python3
"""Run J4.2 on all 20 maps across multiple seeds with auditable aggregation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time

from run_l_search_v5j3_all20 import historical_v3, run_map, save
from run_l_strike_v3_all20 import MAPS


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(rows: list[dict], seeds: list[int]) -> dict:
    by_seed = []
    for seed in seeds:
        subset = [row for row in rows if row["seed"] == seed]
        dark_total = sum(row["dark_total"] for row in subset)
        discovered = sum(row["dark_discovered"] for row in subset)
        destroyed = sum(row["dark_destroyed"] for row in subset)
        by_seed.append({
            "seed": seed,
            "completed_maps": len(subset),
            "mean_score": statistics.fmean(row["score"] for row in subset) if subset else None,
            "dark_total": dark_total,
            "dark_discovered": discovered,
            "dark_destroyed": destroyed,
            "dark_discovery_rate": discovered / dark_total if dark_total else None,
            "dark_destroy_rate": destroyed / dark_total if dark_total else None,
            "destroyed_per_discovered": destroyed / discovered if discovered else None,
            "recovery_assignments": sum(row["recovery_assignments"] for row in subset),
        })

    by_map = []
    for map_name in MAPS:
        subset = [row for row in rows if row["map"] == map_name]
        scores = [row["score"] for row in subset]
        by_map.append({
            "map": map_name,
            "completed_seeds": len(subset),
            "mean_score": statistics.fmean(scores) if scores else None,
            "score_std": sample_std(scores),
            "minimum_score": min(scores) if scores else None,
            "maximum_score": max(scores) if scores else None,
            "dark_total": sum(row["dark_total"] for row in subset),
            "dark_discovered": sum(row["dark_discovered"] for row in subset),
            "dark_destroyed": sum(row["dark_destroyed"] for row in subset),
            "recovery_assignments": sum(row["recovery_assignments"] for row in subset),
        })

    seed_means = [row["mean_score"] for row in by_seed if row["mean_score"] is not None]
    scores = [row["score"] for row in rows]
    dark_total = sum(row["dark_total"] for row in rows)
    discovered = sum(row["dark_discovered"] for row in rows)
    destroyed = sum(row["dark_destroyed"] for row in rows)
    return {
        "completed_runs": len(rows),
        "total_runs": len(seeds) * len(MAPS),
        "mean_score_all_runs": statistics.fmean(scores) if scores else None,
        "score_std_all_runs": sample_std(scores),
        "mean_of_seed_means": statistics.fmean(seed_means) if seed_means else None,
        "seed_mean_std": sample_std(seed_means),
        "dark_total": dark_total,
        "dark_discovered": discovered,
        "dark_destroyed": destroyed,
        "dark_discovery_rate": discovered / dark_total if dark_total else None,
        "dark_destroy_rate": destroyed / dark_total if dark_total else None,
        "destroyed_per_discovered": destroyed / discovered if discovered else None,
        "recovery_assignments": sum(row["recovery_assignments"] for row in rows),
        "by_seed": by_seed,
        "by_map": by_map,
    }


def write_report(path: Path, summary: dict) -> None:
    lines = [
        "# J4.2 五 Seed × 20 图评估",
        "",
        f"状态：{summary['status']}；完成 {summary['completed_runs']}/{summary['total_runs']} 局。",
    ]
    if summary["mean_score_all_runs"] is not None:
        lines.extend([
            f"100局总均分 {summary['mean_score_all_runs']:.4f}，逐局标准差 "
            f"{summary['score_std_all_runs']:.4f}；五个seed均分的标准差 "
            f"{summary['seed_mean_std']:.4f}。",
            f"暗巢发现 {summary['dark_discovered']}/{summary['dark_total']} "
            f"({summary['dark_discovery_rate']:.2%})，摧毁 "
            f"{summary['dark_destroyed']}/{summary['dark_total']} "
            f"({summary['dark_destroy_rate']:.2%})，发现后转化率 "
            f"{summary['destroyed_per_discovered']:.2%}。",
            "",
            "|seed|完成图数|均分|暗巢发现|暗巢摧毁|恢复派发|",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for row in summary["by_seed"]:
            mean = "-" if row["mean_score"] is None else f"{row['mean_score']:.4f}"
            lines.append(
                f"|{row['seed']}|{row['completed_maps']}|{mean}|"
                f"{row['dark_discovered']}/{row['dark_total']}|"
                f"{row['dark_destroyed']}/{row['dark_total']}|"
                f"{row['recovery_assignments']}|"
            )
        lines.extend([
            "",
            "|图|完成seed数|均分|标准差|最低|最高|暗巢发现|暗巢摧毁|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in summary["by_map"]:
            if row["mean_score"] is None:
                lines.append(f"|{row['map']}|0|-|-|-|-|0/0|0/0|")
            else:
                lines.append(
                    f"|{row['map']}|{row['completed_seeds']}|{row['mean_score']:.4f}|"
                    f"{row['score_std']:.4f}|{row['minimum_score']:.4f}|"
                    f"{row['maximum_score']:.4f}|{row['dark_discovered']}/{row['dark_total']}|"
                    f"{row['dark_destroyed']}/{row['dark_total']}|"
                )
    lines.extend([
        "",
        "五个seed同时改变仿真随机过程；该统计衡量跨seed稳健性，不是相同初始条件的五次重复。",
        "官方对象地址排序保留。运行时仅使用合法局部观测；引擎真值仅用于赛后归因。",
        f"失败记录：{summary['failures']}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--h-workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    if not seeds or any(not 0 <= seed <= 2 ** 32 - 1 for seed in seeds):
        parser.error("--seeds must contain distinct uint32 values")
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be 1..32")
    if not 1 <= args.h_workers <= args.workers:
        parser.error("--h-workers must be 1..workers")

    _, references = historical_v3()
    root = args.out.resolve()
    files = [
        "user_agents/cz_ppo/policy.py",
        "user_agents/cz_ppo/l_search/strike_conversion.py",
        "user_agents/cz_ppo/l_search/rolling_coverage.py",
        "user_agents/cz_ppo/l_search/lane_guard.py",
        "tools/run_l_search_v1_gate.py",
        "tools/run_l_search_v5j3_all20.py",
        "tools/run_l_search_v5j42_all20.py",
        "tools/run_l_search_v5j42_multiseed.py",
        "tools/run_l_strike_v3_all20.py",
        "tools/audit_l_search_shadow.py",
        "tools/l_interception_audit.py",
        "evaluation/attribution.py",
        "scenarios/cases/reward.py",
    ] + [f"scenarios/{name}.json" for name in MAPS]
    hashes = {name: digest(ROOT / name) for name in files}
    tasks = [(seed, map_name) for seed in seeds for map_name in MAPS]
    rows: list[dict] = []
    if root.exists():
        if not args.resume:
            raise FileExistsError(f"output directory exists; pass --resume: {root}")
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        if (
            protocol.get("version") != "V5-J4.2-multiseed"
            or protocol.get("seeds") != seeds
            or protocol.get("maps") != list(MAPS)
            or protocol.get("source_sha256") != hashes
        ):
            raise RuntimeError("resume protocol or source hashes do not match")
        stamp = int(time.time())
        for seed, map_name in tasks:
            folder = root / "seeds" / f"seed_{seed}" / "maps" / map_name
            result = folder / "result.json"
            status = folder / "status.json"
            if result.is_file() and status.is_file():
                value = json.loads(result.read_text(encoding="utf-8"))
                state = json.loads(status.read_text(encoding="utf-8"))
                if state.get("status") == "complete" and value.get("seed") == seed:
                    rows.append(value)
                    continue
            if folder.exists():
                archive = root / "interrupted" / f"seed_{seed}" / f"{map_name}_{stamp}"
                archive.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(archive)
    else:
        root.mkdir(parents=True)
        for name in files:
            destination = root / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
        save(root / "protocol.json", {
            "version": "V5-J4.2-multiseed",
            "seeds": seeds,
            "maps": list(MAPS),
            "workers": args.workers,
            "h_workers": args.h_workers,
            "fresh_runs": len(seeds) * len(MAPS),
            "reused_runs": 0,
            "blue": "b0_fixed_ratio_random",
            "red": "frozen CZ + V12-R3 PPO + tier-adaptive J4.2 L search/strike",
            "official_object_address_order_retained": True,
            "runtime_truth_feedback": False,
            "posthoc_attribution_truth": True,
            "seed_note": "Seeds change simulation randomness; they are not repeated identical initial states.",
            "source_sha256": hashes,
        })

    completed = {(row["seed"], row["map"]) for row in rows}
    pending = [
        {"seed": seed, "map": map_name}
        for seed, map_name in tasks
        if (seed, map_name) not in completed
    ]
    failures: dict[str, str] = {}
    started = time.monotonic()
    h_slots = threading.Semaphore(args.h_workers)

    def publish() -> None:
        current = aggregate(rows, seeds)
        save(root / "status.json", {
            "status": "running" if pending else "failed" if failures else "complete",
            "completed": len(rows),
            "total": len(tasks),
            "pending": pending,
            "failures": failures,
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_epoch": time.time(),
            "by_seed": current["by_seed"],
        })
        save(root / "partial_results.json", sorted(rows, key=lambda row: (seeds.index(row["seed"]), MAPS.index(row["map"]))))

    def execute(seed: int, map_name: str) -> dict:
        seed_root = root / "seeds" / f"seed_{seed}"
        if map_name.startswith("H"):
            with h_slots:
                row = run_map(seed_root, map_name, references[map_name], "j42", seed)
        else:
            row = run_map(seed_root, map_name, references[map_name], "j42", seed)
        row["seed"] = seed
        save(Path(row["artifact"]) / "result.json", row)
        return row

    publish()
    remaining = [item for item in tasks if item not in completed]
    order = sorted(
        remaining,
        key=lambda item: (1 if item[1].startswith("H") else 0, item[0], item[1]),
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, seed, map_name): (seed, map_name) for seed, map_name in order}
        for future in as_completed(futures):
            seed, map_name = futures[future]
            pending.remove({"seed": seed, "map": map_name})
            key = f"seed_{seed}/{map_name}"
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[key] = repr(error)
            publish()

    changed = [name for name, expected in hashes.items() if digest(ROOT / name) != expected]
    if changed:
        failures["source_changed"] = changed
    rows.sort(key=lambda row: (seeds.index(row["seed"]), MAPS.index(row["map"])))
    summary = aggregate(rows, seeds)
    summary.update({
        "status": "failed" if failures else "complete",
        "seeds": seeds,
        "maps": list(MAPS),
        "failures": failures,
        "elapsed_seconds": time.monotonic() - started,
    })
    save(root / "summary.json", summary)
    write_report(root / "REPORT_ZH.md", summary)
    publish()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
