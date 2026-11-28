#!/usr/bin/env python3
"""Fresh V5-S/V5-T/V5-J2 comparison on the eight L-search miss maps."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from run_l_strike_v3_all20 import merge_target_audit


ROOT = Path(__file__).resolve().parents[1]
MAPS = ("E05", "M02", "M03", "H02", "H03", "H05", "H07", "H08")
VARIANTS = ("v5s", "v5t", "v5j2")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def run(root: Path, map_name: str, variant: str) -> dict:
    folder = root / variant / map_name
    command = [
        sys.executable,
        "-B",
        str(ROOT / "tools/run_l_search_v1_gate.py"),
        "--map", map_name,
        "--out", str(folder),
        "--gap-repair",
        "--strike-conversion",
        "--attribution",
        "--search-v5",
    ]
    if variant == "v5t":
        command.append("--search-v5-topup-retry")
    elif variant == "v5j2":
        command.append("--search-v5-joint-v2")
    subprocess.run(command, cwd=ROOT, check=True)
    status = load(folder / "status.json")
    expected = {
        "search_v5_active": True,
        "search_v5_joint_active": False,
        "search_v5_topup_retry_active": variant == "v5t",
        "search_v5_joint_v2_active": variant == "v5j2",
        "strike_v4_precision_active": False,
        "strike_v4b_recovery_active": False,
    }
    if any(status.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"{map_name}/{variant}: unexpected flags {status}")

    target_audit = merge_target_audit(folder, map_name)
    targets = target_audit["dark_targets"]
    adapter = load(folder / "cz_adapter_audit.json")
    score = load(folder / "example_evaluation.json")["score"]
    discovered = [row for row in targets if row["legal_l_discovered"]]
    destroyed = [row for row in targets if row["destroyed"]]
    missed = Counter(row["primary_cause"] for row in targets if not row["destroyed"])
    strike = adapter["l_strike_v3"]
    events = strike.get("events", [])
    group_metrics = [
        group.get("metrics", {}) for group in strike.get("groups", {}).values()
    ]
    row = {
        "map": map_name,
        "variant": variant,
        "dark_total": len(targets),
        "dark_discovered": len(discovered),
        "dark_destroyed": len(destroyed),
        "conversion": len(destroyed) / len(discovered) if discovered else 0.0,
        "dark_score": 100.0 * len(destroyed) / score["total_objective_weight"],
        "total_score": score["score"],
        "undiscovered": [row["target_id"] for row in targets if not row["legal_l_discovered"]],
        "not_dispatched": [
            row["target_id"] for row in targets
            if row["primary_cause"] == "discovered_but_not_dispatched"
        ],
        "missed_causes": dict(missed),
        "keeper_borrows": sum(bool(event.get("borrowed_search_keeper")) for event in events),
        "primary_assignments": sum(event.get("wave") == "primary" for event in events),
        "topup_assignments": sum(event.get("wave") == "topup" for event in events),
        "recovery_assignments": sum(event.get("wave") == "recovery" for event in events),
        "turn_rejections": sum(metric.get("turn_rejections", 0) for metric in group_metrics),
        "progress_retirements": sum(
            metric.get("progress_retirements", 0) for metric in group_metrics
        ),
        "deadline_retirements": sum(
            metric.get("deadline_retirements", 0) for metric in group_metrics
        ),
        "coverage": adapter["l_search_v1_gap_repair"]["metrics"],
        "artifact": str(folder),
    }
    save(folder / "result.json", row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)

    files = [
        "user_agents/cz_ppo/policy.py",
        "user_agents/cz_ppo/l_search/rolling_coverage.py",
        "user_agents/cz_ppo/l_search/lane_guard.py",
        "user_agents/cz_ppo/l_search/strike_conversion.py",
        "tools/run_l_search_v1_gate.py",
        "tools/run_l_search_v5j2_paired.py",
        "tools/run_l_strike_v3_all20.py",
        "evaluation/attribution.py",
    ] + [f"scenarios/{name}.json" for name in MAPS]
    hashes = {}
    for name in files:
        content = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        snapshot = root / "source_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(content)
    save(root / "protocol.json", {
        "maps": list(MAPS),
        "seed": 2,
        "variants": list(VARIANTS),
        "fresh_runs": len(MAPS) * len(VARIANTS),
        "workers": args.workers,
        "v5t": ["V5-S plus empty-topup retry only"],
        "v5j2": [
            "turn-aware candidate admission with conservative turn ETA",
            "progress/deadline retirement and legal fresh-track recovery waves",
            "candidate scarcity then minimum life/ETA slack target priority",
            "same-lane keeper borrowing only with immediate replacement",
        ],
        "frozen": [
            "V5 rolling search geometry",
            "initial plans and satellite",
            "H/M policy",
            "PPO checkpoint",
            "native address ordering",
        ],
        "gates": {
            "discovery": "V5-J2 >= fresh V5-S",
            "destruction": "V5-J2 > both fresh V5-S and V5-T",
            "not_dispatched": "V5-J2 < fresh V5-S",
        },
        "limitations": [
            "one run per variant and map",
            "native address order remains non-bitwise-deterministic",
            "engine truth is used only after the episode for attribution",
        ],
        "source_sha256": hashes,
    })

    jobs = [
        (name, variant)
        for name in sorted(MAPS, key=lambda value: (not value.startswith("H"), value))
        for variant in VARIANTS
    ]
    pending = [f"{variant}/{name}" for name, variant in jobs]
    rows, failures = [], {}
    started = time.monotonic()

    def publish() -> None:
        save(root / "status.json", {
            "status": "running" if pending else "failed" if failures else "complete",
            "completed": len(rows),
            "total": len(jobs),
            "pending": pending,
            "failures": failures,
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_epoch": time.time(),
        })
        save(root / "partial_results.json", rows)

    publish()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run, root, name, variant): f"{variant}/{name}"
            for name, variant in jobs
        }
        for future in as_completed(futures):
            key = futures[future]
            pending.remove(key)
            try:
                rows.append(future.result())
            except Exception as error:
                failures[key] = repr(error)
            publish()

    changed = [
        name for name, digest in hashes.items()
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
    ]
    if changed:
        failures["source_changed"] = changed
    pairs = []
    for name in MAPS:
        variants = {row["variant"]: row for row in rows if row["map"] == name}
        if len(variants) == len(VARIANTS):
            pairs.append({"map": name, **variants})
    aggregates = {}
    for variant in VARIANTS:
        aggregate = {
            "dark_total": sum(pair[variant]["dark_total"] for pair in pairs),
            "discovered": sum(pair[variant]["dark_discovered"] for pair in pairs),
            "destroyed": sum(pair[variant]["dark_destroyed"] for pair in pairs),
            "not_dispatched": sum(len(pair[variant]["not_dispatched"]) for pair in pairs),
            "recovery_assignments": sum(pair[variant]["recovery_assignments"] for pair in pairs),
        }
        aggregate["conversion"] = (
            aggregate["destroyed"] / aggregate["discovered"]
            if aggregate["discovered"] else None
        )
        aggregates[variant] = aggregate
    summary = {
        "status": "failed" if failures else "complete",
        "failures": failures,
        "completed_triplets": len(pairs),
        "aggregates": aggregates,
        "pairs": pairs,
    }
    save(root / "summary.json", summary)
    lines = [
        "# V5-J2 搜索与打击转化三组配对评估",
        "",
        f"完成三组配对 {len(pairs)}/8。",
        "",
        "|图|发现 S/T/J2|摧毁 S/T/J2|未派发 S/T/J2|J2恢复派发|",
        "|---|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        s, t, j = pair["v5s"], pair["v5t"], pair["v5j2"]
        lines.append(
            f"|{pair['map']}|{s['dark_discovered']}/{t['dark_discovered']}/{j['dark_discovered']}|"
            f"{s['dark_destroyed']}/{t['dark_destroyed']}/{j['dark_destroyed']}|"
            f"{len(s['not_dispatched'])}/{len(t['not_dispatched'])}/{len(j['not_dispatched'])}|"
            f"{j['recovery_assignments']}|"
        )
    lines += ["", f"汇总：{aggregates}", f"失败：{failures}"]
    (root / "REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    publish()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
