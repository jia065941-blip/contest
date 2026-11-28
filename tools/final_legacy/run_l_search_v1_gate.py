#!/usr/bin/env python3
"""Run frozen CZ+PPO with no-feedback L trace, then audit Search Skill V1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from l_interception_audit import build_l_interception_audit


ROOT = Path(__file__).resolve().parents[1]
MAPS = tuple(
    [f"E{index:02d}" for index in range(1, 7)]
    + [f"M{index:02d}" for index in range(1, 7)]
    + [f"H{index:02d}" for index in range(1, 9)]
)


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def baseline_score(path: Path | None, map_name: str) -> float | None:
    if path is None:
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    row = next((item for item in summary["rows"] if item["map"] == map_name), None)
    return None if row is None else float(row["score"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, choices=MAPS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--active", action="store_true", help="replace L search routes with V1")
    parser.add_argument(
        "--lane-guard",
        action="store_true",
        help="preserve one current L searcher per represented lane",
    )
    parser.add_argument(
        "--gap-repair",
        action="store_true",
        help="redirect three redundant L searchers to observed coverage holes",
    )
    parser.add_argument(
        "--strike-conversion",
        action="store_true",
        help="close legal dark discoveries with ETA-gated L primary/top-up waves",
    )
    parser.add_argument(
        "--strike-v4-precision",
        action="store_true",
        help="clear L vertical manoeuvre near a dark target and use conservative ETA admission",
    )
    parser.add_argument(
        "--attribution",
        action="store_true",
        help="enable trusted post-hoc attribution without policy feedback",
    )
    parser.add_argument("--strike-v4b-recovery", action="store_true")
    parser.add_argument("--search-v5", action="store_true")
    parser.add_argument("--search-v5-joint", action="store_true")
    parser.add_argument("--search-v5-topup-retry", action="store_true")
    parser.add_argument("--search-v5-joint-v2", action="store_true")
    parser.add_argument(
        "--search-v5-joint-v3",
        action="store_true",
        help=(
            "use soft heading ETA/ranking, primary-first allocation, one nearby "
            "two-L recovery, and 120-step sustained-away evidence"
        ),
    )
    parser.add_argument(
        "--search-v5-joint-v4",
        action="store_true",
        help=(
            "tier-adaptive J4: V3-style E/M search with two attack-ready L and "
            "30-step convergence recovery; retain J3 on H"
        ),
    )
    parser.add_argument(
        "--search-v5-joint-v41",
        action="store_true",
        help=(
            "tier-adaptive J4.1: retain E/M attack reserve and H J3 search, "
            "but require conservative two-hit follow-up evidence"
        ),
    )
    parser.add_argument(
        "--search-v5-joint-v42",
        action="store_true",
        help=(
            "tier-adaptive J4.2: retain J4.1 on E/M; on H reserve two L and "
            "admit one <=10 km two-L follow-up from current legal activity"
        ),
    )
    parser.add_argument(
        "--search-v5-joint-v43",
        action="store_true",
        help=(
            "tier-adaptive J4.3: release completed L search routes into a "
            "search/strike lifecycle and close a bounded two-hit debt"
        ),
    )
    parser.add_argument(
        "--search-v5-joint-v431",
        action="store_true",
        help=(
            "J4.3.1: restore frozen E/M eligibility, release only individual "
            "L reaching the public forward boundary, and replace failed debt commitments"
        ),
    )
    args = parser.parse_args()
    if not 0 <= args.seed <= 2 ** 32 - 1:
        parser.error("--seed must be 0..4294967295")
    if (
        args.search_v5_joint
        or args.search_v5_topup_retry
        or args.search_v5_joint_v2
        or args.search_v5_joint_v3
        or args.search_v5_joint_v4
        or args.search_v5_joint_v41
        or args.search_v5_joint_v42
        or args.search_v5_joint_v43
        or args.search_v5_joint_v431
    ) and not args.search_v5:
        parser.error("V5 strike variants require --search-v5")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    config = {
        "agent": str(ROOT / "user_agents/cz_ppo/__init__.py"),
        "scenario": str(ROOT / "scenarios" / f"{args.map}.json"),
        "seed": args.seed,
        "blue_mode": str(ROOT / "blue_defense/immediate/b0_fixed_ratio_random.py"),
        "render_mode": "none",
        "output_dir": str(output),
        "logging": {
            "enabled": False,
            "state_interval_steps": 100,
            "events": False,
            "actions": False,
            "example_evaluation": True,
            "attribution_evaluation": args.attribution,
        },
    }
    config_path = output / "run.yaml"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    save(output / "status.json", {
        "status": "running",
        "map": args.map,
        "seed": args.seed,
        "shadow_only": not (args.active or args.lane_guard or args.gap_repair or args.strike_conversion),
        "route_override_active": args.active,
        "lane_guard_active": args.lane_guard,
        "gap_repair_active": args.gap_repair,
        "strike_conversion_active": args.strike_conversion,
        "strike_v4_precision_active": args.strike_v4_precision,
        "strike_v4b_recovery_active": args.strike_v4b_recovery,
        "search_v5_active": args.search_v5,
        "search_v5_joint_active": args.search_v5_joint,
        "search_v5_topup_retry_active": args.search_v5_topup_retry,
        "search_v5_joint_v2_active": args.search_v5_joint_v2,
        "search_v5_joint_v3_active": args.search_v5_joint_v3,
        "search_v5_joint_v4_active": args.search_v5_joint_v4,
        "search_v5_joint_v41_active": args.search_v5_joint_v41,
        "search_v5_joint_v42_active": args.search_v5_joint_v42,
        "search_v5_joint_v43_active": args.search_v5_joint_v43,
        "search_v5_joint_v431_active": args.search_v5_joint_v431,
        "attribution_active": args.attribution,
        "fed_back_to_policy": False,
        "started_at_epoch": time.time(),
    })
    environment = os.environ.copy()
    environment.update({
        "CZ_MAP": args.map,
        "CZ_OUTPUT_DIR": str(output),
        "CZ_L_SEARCH_SHADOW": "1",
        "CZ_L_SEARCH_V1_ACTIVE": "1" if args.active else "0",
        "CZ_L_SEARCH_V1_LANE_GUARD": "1" if args.lane_guard else "0",
        "CZ_L_SEARCH_V1_GAP_REPAIR": "1" if args.gap_repair else "0",
        "CZ_L_STRIKE_V3": "1" if args.strike_conversion else "0",
        "CZ_L_STRIKE_V4_PRECISION": "1" if args.strike_v4_precision else "0",
        "CZ_L_STRIKE_V4B_RECOVERY": "1" if args.strike_v4b_recovery else "0",
        "CZ_L_SEARCH_V5": "1" if args.search_v5 else "0",
        "CZ_L_SEARCH_V5_JOINT": "1" if args.search_v5_joint else "0",
        "CZ_L_SEARCH_V5_TOPUP_RETRY": "1" if args.search_v5_topup_retry else "0",
        "CZ_L_SEARCH_V5_JOINT_V2": "1" if args.search_v5_joint_v2 else "0",
        "CZ_L_SEARCH_V5_JOINT_V3": "1" if args.search_v5_joint_v3 else "0",
        "CZ_L_SEARCH_V5_JOINT_V4": "1" if args.search_v5_joint_v4 else "0",
        "CZ_L_SEARCH_V5_JOINT_V41": "1" if args.search_v5_joint_v41 else "0",
        "CZ_L_SEARCH_V5_JOINT_V42": "1" if args.search_v5_joint_v42 else "0",
        "CZ_L_SEARCH_V5_JOINT_V43": "1" if args.search_v5_joint_v43 else "0",
        "CZ_L_SEARCH_V5_JOINT_V431": "1" if args.search_v5_joint_v431 else "0",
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
    with (output / "console.log").open("wb") as stream:
        process = subprocess.run(
            [sys.executable, "-B", str(ROOT / "main.py"), "--config", str(config_path)],
            cwd=ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        save(output / "status.json", {
            "status": "failed",
            "map": args.map,
            "exit_code": process.returncode,
            "elapsed_seconds": time.monotonic() - started,
        })
        return process.returncode
    trace = output / "l_search_shadow.jsonl.gz"
    if not trace.is_file():
        raise RuntimeError("completed simulation did not produce L shadow trace")
    audit_dir = output / "l_search_audit"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "tools/audit_l_search_shadow.py"),
            str(trace),
            str(audit_dir),
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )
    evaluation = json.loads((output / "example_evaluation.json").read_text(encoding="utf-8"))
    if args.attribution:
        attribution = json.loads((output / "attribution.json").read_text(encoding="utf-8"))
        save(output / "l_interception_audit.json", build_l_interception_audit(attribution))
    score = float(evaluation["score"]["score"])
    reference = baseline_score(args.baseline_summary, args.map)
    save(output / "status.json", {
        "status": "complete",
        "map": args.map,
        "seed": args.seed,
        "shadow_only": not (args.active or args.lane_guard or args.gap_repair or args.strike_conversion),
        "route_override_active": args.active,
        "lane_guard_active": args.lane_guard,
        "gap_repair_active": args.gap_repair,
        "strike_conversion_active": args.strike_conversion,
        "strike_v4_precision_active": args.strike_v4_precision,
        "strike_v4b_recovery_active": args.strike_v4b_recovery,
        "search_v5_active": args.search_v5,
        "search_v5_joint_active": args.search_v5_joint,
        "search_v5_topup_retry_active": args.search_v5_topup_retry,
        "search_v5_joint_v2_active": args.search_v5_joint_v2,
        "search_v5_joint_v3_active": args.search_v5_joint_v3,
        "search_v5_joint_v4_active": args.search_v5_joint_v4,
        "search_v5_joint_v41_active": args.search_v5_joint_v41,
        "search_v5_joint_v42_active": args.search_v5_joint_v42,
        "search_v5_joint_v43_active": args.search_v5_joint_v43,
        "search_v5_joint_v431_active": args.search_v5_joint_v431,
        "attribution_active": args.attribution,
        "fed_back_to_policy": False,
        "score": score,
        "baseline_score": reference,
        "score_delta": None if reference is None else score - reference,
        "elapsed_seconds": time.monotonic() - started,
        "trace": str(trace),
        "audit": str(audit_dir / "audit.json"),
        "l_interception_audit": (
            str(output / "l_interception_audit.json") if args.attribution else None
        ),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
