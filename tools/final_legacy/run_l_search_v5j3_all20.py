#!/usr/bin/env python3
"""Fresh seed-2 V5-J3/J4 all-20 evaluation with V3 historical comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from run_l_strike_v3_all20 import MAPS, merge_target_audit


ROOT = Path(__file__).resolve().parents[1]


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


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_v3() -> tuple[dict, dict]:
    path = ROOT / "results/l_strike_v3_all20_seed2_20261120/summary.json"
    summary = load(path)
    if summary["status"] != "complete" or len(summary["rows"]) != 20:
        raise RuntimeError("historical V3 baseline is incomplete")
    references = {}
    for row in summary["rows"]:
        evaluation = load(Path(row["artifact"]) / "example_evaluation.json")["score"]
        references[row["map"]] = {
            "score": float(row["score"]),
            "dark_discovered": int(row["dark_discovered"]),
            "dark_destroyed": int(row["dark_destroyed"]),
            "dark_score": 100.0 * int(row["dark_destroyed"]) / float(
                evaluation["total_objective_weight"]
            ),
        }
    return summary, references


def run_map(
    root: Path,
    map_name: str,
    reference: dict,
    variant: str = "j3",
    seed: int = 2,
) -> dict:
    folder = root / "maps" / map_name
    variant_flag = {"j3": "v3", "j4": "v4", "j41": "v41", "j42": "v42", "j43": "v43", "j431": "v431"}[variant]
    command = [
        sys.executable,
        "-B",
        str(ROOT / "tools/run_l_search_v1_gate.py"),
        "--map", map_name,
        "--out", str(folder),
        "--seed", str(seed),
        "--gap-repair",
        "--strike-conversion",
        "--attribution",
        "--search-v5",
        f"--search-v5-joint-{variant_flag}",
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return summarize_map(folder, map_name, reference, variant)


def summarize_map(folder: Path, map_name: str, reference: dict, variant: str = "j3") -> dict:
    status = load(folder / "status.json")
    variant_status = {"j3": "v3", "j4": "v4", "j41": "v41", "j42": "v42", "j43": "v43", "j431": "v431"}[variant]
    required_flags = {
        "search_v5_active": True,
        f"search_v5_joint_{variant_status}_active": True,
        "search_v5_joint_v2_active": False,
        "strike_v4_precision_active": False,
        "strike_v4b_recovery_active": False,
    }
    if any(status.get(key) != value for key, value in required_flags.items()):
        raise RuntimeError(f"{map_name}: unexpected runtime flags {status}")

    target_audit = merge_target_audit(folder, map_name)
    targets = target_audit["dark_targets"]
    adapter = load(folder / "cz_adapter_audit.json")
    score = load(folder / "example_evaluation.json")["score"]
    strike = adapter["l_strike_v3"]
    events = strike.get("events", [])
    groups = list(strike.get("groups", {}).values())
    configured = [group for group in groups if group.get("enabled")]
    common_invalid = any(
        not group.get("primary_wave_priority")
        or not group.get("soft_heading")
        or not group.get("recovery_guardrails")
        or float(group.get("recovery_max_distance_m", 0.0)) > 10_000.0
        for group in configured
    )
    progress_invalid = any(
        (
            (variant in ("j3", "j41") or map_name.startswith("H"))
            and (not group.get("sustained_away_progress")
                 or int(group.get("progress_window_steps", 0)) < 120)
        )
        or (
            variant == "j4"
            and not map_name.startswith("H")
            and (group.get("sustained_away_progress")
                 or int(group.get("progress_window_steps", 0)) != 30)
        )
        for group in configured
    )
    if not configured or common_invalid or progress_invalid:
        raise RuntimeError(
            f"{map_name}: V5-{variant.upper()} contract was not active in every strike group"
        )
    profile = adapter.get("l_search_v5", {})
    if variant == "j4":
        expected_profile = "dense_h_j3" if map_name.startswith("H") else "sparse_em_v3_search_fast_strike"
        if profile.get("profile") != expected_profile:
            raise RuntimeError(f"{map_name}: unexpected J4 tier profile {profile}")
        if map_name.startswith(("E", "M")) and len(profile.get("attack_ready_keys", [])) != 2:
            raise RuntimeError(f"{map_name}: J4 did not reserve two attack-ready L")
    if variant == "j41":
        expected_profile = (
            "dense_h_j3"
            if map_name.startswith("H")
            else "sparse_em_v3_search_conservative_strike"
        )
        if profile.get("profile") != expected_profile:
            raise RuntimeError(f"{map_name}: unexpected J4.1 tier profile {profile}")
        if map_name.startswith(("E", "M")) and len(profile.get("attack_ready_keys", [])) != 2:
            raise RuntimeError(f"{map_name}: J4.1 did not reserve two attack-ready L")
        if map_name.startswith(("E", "M")):
            if any(
                group.get("followup_max_distance_m") != 10_000.0
                or int(group.get("minimum_active_for_recovery", 0)) != 2
                or not group.get("recovery_not_before_two_hit")
                for group in configured
            ):
                raise RuntimeError(f"{map_name}: J4.1 conservative follow-up contract is inactive")
        elif any(
            group.get("followup_max_distance_m") is not None
            or int(group.get("minimum_active_for_recovery", 0)) != 3
            or group.get("recovery_not_before_two_hit")
            for group in configured
        ):
            raise RuntimeError(f"{map_name}: J4.1 altered the frozen H/J3 strike contract")
    if variant == "j42":
        expected_profile = (
            "dense_h_j42"
            if map_name.startswith("H")
            else "sparse_em_v3_search_conservative_strike"
        )
        if profile.get("profile") != expected_profile:
            raise RuntimeError(f"{map_name}: unexpected J4.2 tier profile {profile}")
        if len(profile.get("attack_ready_keys", [])) != 2:
            raise RuntimeError(f"{map_name}: J4.2 did not reserve two attack-ready L")
        if map_name.startswith("H") and any(
            group.get("followup_max_distance_m") != 10_000.0
            or int(group.get("minimum_active_for_recovery", 0)) != 2
            or not group.get("recovery_not_before_two_hit")
            or not group.get("reported_active_for_recovery")
            or not group.get("single_followup_wave")
            or int(group.get("maximum_followup_size", 0)) != 2
            or len(group.get("deferred_primary_keys", [])) != 2
            for group in configured
        ):
            raise RuntimeError(f"{map_name}: J4.2 H follow-up contract is inactive")
        if map_name.startswith(("E", "M")) and any(
            group.get("followup_max_distance_m") != 10_000.0
            or int(group.get("minimum_active_for_recovery", 0)) != 2
            or not group.get("recovery_not_before_two_hit")
            or group.get("reported_active_for_recovery")
            or group.get("single_followup_wave")
            for group in configured
        ):
            raise RuntimeError(f"{map_name}: J4.2 changed the frozen E/M J4.1 contract")
    if variant == "j43":
        expected_profile = (
            "dense_h_j43_lifecycle_debt"
            if map_name.startswith("H")
            else "sparse_em_j43_lifecycle_debt"
        )
        if profile.get("profile") != expected_profile or not profile.get("lifecycle_enabled"):
            raise RuntimeError(f"{map_name}: J4.3 lifecycle profile is inactive {profile}")
        if len(profile.get("attack_ready_keys", [])) != 2:
            raise RuntimeError(f"{map_name}: J4.3 did not reserve two attack-ready L")
        if any(
            not group.get("two_hit_debt_enabled")
            or int(group.get("debt_required_hits", 0)) != 2
            or int(group.get("debt_followup_budget", 0)) != 2
            or not group.get("dynamic_followup_feasibility")
            for group in configured
        ):
            raise RuntimeError(f"{map_name}: J4.3 two-hit debt contract is inactive")
    if variant == "j431":
        expected_profile = (
            "dense_h_j431_boundary_lifecycle_debt"
            if map_name.startswith("H")
            else "sparse_em_j431_boundary_lifecycle_debt"
        )
        lifecycle = adapter.get("l_lifecycle", {})
        if (
            profile.get("profile") != expected_profile
            or not profile.get("lifecycle_enabled")
            or not lifecycle.get("boundary_release_enabled")
        ):
            raise RuntimeError(f"{map_name}: J4.3.1 boundary lifecycle is inactive")
        if map_name.startswith(("E", "M")) and adapter[
            "l_search_v1_lane_guard"
        ].get("enabled"):
            raise RuntimeError(f"{map_name}: J4.3.1 did not restore frozen E/M eligibility")
        if len(profile.get("attack_ready_keys", [])) != 2:
            raise RuntimeError(f"{map_name}: J4.3.1 did not reserve two attack-ready L")
        if any(
            not group.get("two_hit_debt_enabled")
            or not group.get("debt_commitment_replacement")
            or int(group.get("debt_followup_budget", 0)) != 2
            or not group.get("dynamic_followup_feasibility")
            for group in configured
        ):
            raise RuntimeError(f"{map_name}: J4.3.1 debt replacement contract is inactive")

    metrics = [group.get("metrics", {}) for group in groups]
    missed = Counter(row["primary_cause"] for row in targets if not row["destroyed"])
    recovery_events = [event for event in events if event.get("wave") == "recovery"]
    recovery_by_target = Counter(int(event["target_id"]) for event in recovery_events)
    for group in groups:
        for target_id, ledger in group.get("targets", {}).items():
            count = sum(
                dispatch.get("wave") == "recovery"
                for dispatch in ledger.get("dispatches", [])
            )
            if count > 2:
                raise RuntimeError(
                    f"{map_name}: group ledger {target_id} has more than two recovery units"
                )
            if variant in ("j43", "j431"):
                followups = sum(
                    dispatch.get("wave") in {"topup", "recovery"}
                    for dispatch in ledger.get("dispatches", [])
                )
                if followups > 2:
                    raise RuntimeError(
                        f"{map_name}: J4.3 ledger {target_id} exceeded its two-L debt budget"
                    )
    if any(float(event["distance_m"]) > 10_000.0 + 1e-6 for event in recovery_events):
        raise RuntimeError(f"{map_name}: recovery dispatch exceeded 10 km")

    discovered = sum(bool(row["legal_l_discovered"]) for row in targets)
    destroyed = sum(bool(row["destroyed"]) for row in targets)
    interception = load(folder / "l_interception_audit.json")
    altitude = load(folder / "l_search_audit" / "altitude_audit.json")
    search_audit = load(folder / "l_search_audit" / "audit.json")
    lifecycle_counts = adapter.get("counts", {})
    total_weight = float(score["total_objective_weight"])
    dark_score = 100.0 * destroyed / total_weight
    row = {
        "map": map_name,
        "score": float(score["score"]),
        "baseline": reference,
        "score_delta": float(score["score"]) - reference["score"],
        "dark_total": len(targets),
        "dark_discovered": discovered,
        "dark_destroyed": destroyed,
        "dark_score": dark_score,
        "dark_score_delta": dark_score - reference["dark_score"],
        "dark_destroy_delta": destroyed - reference["dark_destroyed"],
        "destroyed_per_discovered": destroyed / discovered if discovered else 0.0,
        "not_dispatched": sum(
            row["primary_cause"] == "discovered_but_not_dispatched" for row in targets
        ),
        "missed_causes": dict(missed),
        "primary_assignments": sum(event.get("wave") == "primary" for event in events),
        "topup_assignments": sum(event.get("wave") == "topup" for event in events),
        "recovery_assignments": len(recovery_events),
        "recovery_targets": len(recovery_by_target),
        "maximum_recovery_distance_m": max(
            (float(event["distance_m"]) for event in recovery_events), default=None
        ),
        "turn_rejections": sum(metric.get("turn_rejections", 0) for metric in metrics),
        "recovery_distance_rejections": sum(
            metric.get("recovery_distance_rejections", 0) for metric in metrics
        ),
        "progress_retirements": sum(
            metric.get("progress_retirements", 0) for metric in metrics
        ),
        "deadline_retirements": sum(
            metric.get("deadline_retirements", 0) for metric in metrics
        ),
        "topup_distance_rejections": sum(
            metric.get("topup_distance_rejections", 0) for metric in metrics
        ),
        "all_l_total": int(interception["all_l"]["total"]),
        "all_l_intercepted": int(interception["all_l"]["intercepted"]),
        "all_l_interception_rate": interception["all_l"]["interception_rate"],
        "dark_assigned_l_total": int(interception["dark_assigned_l"]["total"]),
        "dark_assigned_l_intercepted": int(interception["dark_assigned_l"]["intercepted"]),
        "dark_assigned_l_interception_rate": interception["dark_assigned_l"]["interception_rate"],
        "lifecycle_finished_routes": len(
            adapter.get("l_lifecycle", {}).get("strike_ready_keys", [])
        ),
        "lifecycle_strike_ready_transitions": int(
            lifecycle_counts.get("l_lifecycle_transition_strike_ready", 0)
        ),
        "lifecycle_repair_transitions": int(
            lifecycle_counts.get("l_lifecycle_transition_repair", 0)
        ),
        "two_hit_debt_assignments": sum(
            metric.get("two_hit_debt_assignments", 0) for metric in metrics
        ),
        "altitude_samples": int(altitude["sample_count"]),
        "altitude_min_m": float(altitude["min_m"]),
        "altitude_mean_m": float(altitude["mean_m"]),
        "altitude_p95_m": float(altitude["p95_m"]),
        "altitude_max_m": float(altitude["max_m"]),
        "altitude_outside_250m_count": int(altitude["outside_250m_count"]),
        "altitude_outside_500m_count": int(altitude["outside_500m_count"]),
        "final_active_l": int(search_audit["communications"]["final_active_l"]),
        "final_active_lifecycle_phases": search_audit["communications"].get(
            "final_active_lifecycle_phases", {}
        ),
        "artifact": str(folder),
    }
    save(folder / "result.json", row)
    return row


def write_report(path: Path, rows: list[dict], summary: dict, variant: str = "j3") -> None:
    label = variant.upper()
    lines = [
        f"# V5-{label} 全20图评估",
        "",
        f"完成 {len(rows)}/20；状态：{summary['status']}。",
        f"暗巢合法发现 {summary['dark_discovered']}/{summary['dark_total']}，"
        f"摧毁 {summary['dark_destroyed']}/{summary['dark_total']}，"
        f"发现后转化率 {summary['destroyed_per_discovered']:.2%}。",
        f"本次均分 {summary['mean_score']:.4f}；历史V3均分 "
        f"{summary['baseline_mean_score']:.4f}；差值 {summary['mean_score_delta']:+.4f}。",
        f"L高度样本 {summary['altitude_samples']}；全局均值 "
        f"{summary['altitude_mean_m']:.1f} m，范围 "
        f"{summary['altitude_min_m']:.1f}–{summary['altitude_max_m']:.1f} m；"
        f"偏离2000 m超过250 m的比例 {summary['altitude_outside_250m_rate']:.2%}。",
        "",
        f"|图|总分 V3→{label}|暗巢发现|暗巢摧毁 V3→{label}|主波/补击/恢复|全部L拦截率|暗巢派发L拦截率|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"|{row['map']}|{row['baseline']['score']:.4f}→{row['score']:.4f}|"
            f"{row['dark_discovered']}/{row['dark_total']}|"
            f"{row['baseline']['dark_destroyed']}→{row['dark_destroyed']}|"
            f"{row['primary_assignments']}/{row['topup_assignments']}/"
            f"{row['recovery_assignments']}|"
            f"{row['all_l_intercepted']}/{row['all_l_total']} "
            f"({row['all_l_interception_rate']:.2%})|"
            f"{row['dark_assigned_l_intercepted']}/{row['dark_assigned_l_total']} "
            f"({row['dark_assigned_l_interception_rate']:.2%})|"
        )
    lines.extend([
        "",
        "所有20图均为本轮新运行。V3是历史对照；官方对象地址排序保留，"
        "同seed不保证逐分一致，单轮差值不等同于稳定因果收益。",
        "运行期只使用合法局部观测；引擎真值仅用于赛后归因。",
        f"失败记录：{summary['failures']}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--variant", choices=("j3", "j4", "j41", "j42", "j43", "j431"), default="j3")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 20:
        parser.error("--workers must be 1..20")
    if not 0 <= args.seed <= 2 ** 32 - 1:
        parser.error("--seed must be 0..4294967295")

    baseline, references = historical_v3()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    files = [
        "user_agents/cz_ppo/policy.py",
        "user_agents/cz_ppo/l_search/strike_conversion.py",
        "user_agents/cz_ppo/l_search/rolling_coverage.py",
        "user_agents/cz_ppo/l_search/lane_guard.py",
        "user_agents/cz_ppo/l_search/lifecycle.py",
        "user_agents/cz_ppo/l_search/shadow_trace.py",
        "tools/run_l_search_v1_gate.py",
        "tools/run_l_search_v5j3_all20.py",
        "tools/run_l_search_v5j4_all20.py",
        "tools/run_l_search_v5j41_all20.py",
        "tools/run_l_search_v5j42_all20.py",
        "tools/run_l_search_v5j43_all20.py",
        "tools/run_l_search_v5j431_all20.py",
        "tools/run_l_strike_v3_all20.py",
        "tools/audit_l_search_shadow.py",
        "tools/l_interception_audit.py",
        "evaluation/attribution.py",
        "scenarios/cases/reward.py",
    ] + [f"scenarios/{name}.json" for name in MAPS]
    hashes = {name: digest(ROOT / name) for name in files}
    for name in files:
        destination = root / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    save(root / "v3_baseline_summary.json", baseline)
    save(root / "protocol.json", {
        "version": f"V5-{args.variant.upper()}",
        "seed": args.seed,
        "maps": list(MAPS),
        "workers": args.workers,
        "fresh_runs": 20,
        "reused_runs": 0,
        "blue": "b0_fixed_ratio_random",
        "red": (
            "frozen CZ + V12-R3 PPO + tier-adaptive J4.2 L search/strike"
            if args.variant == "j42"
            else "frozen CZ + V12-R3 PPO + J4.3 L lifecycle/two-hit debt"
            if args.variant == "j43"
            else "frozen CZ + V12-R3 PPO + J4.3.1 boundary lifecycle/debt replacement"
            if args.variant == "j431"
            else "frozen CZ + V12-R3 PPO + tier-adaptive J4.1 L search/strike"
            if args.variant == "j41"
            else
            "frozen CZ + V12-R3 PPO + tier-adaptive J4 L search/strike"
            if args.variant == "j4"
            else "frozen CZ + V12-R3 PPO + V5 rolling L search + J3 strike"
        ),
        "runtime_truth_feedback": False,
        "posthoc_attribution_truth": True,
        "official_object_address_order_retained": True,
        "j3_contract": {
            "heading": "soft cosine ETA and ranking; no heading rejection",
            "wave_priority": "all new-target primary waves before topup/recovery",
            "recovery": "one wave per carried target ledger, at most two L, <=10 km",
            "progress": "at least 120 consecutive steps moving away and >=500 m total",
        },
        "j4_contract": None if args.variant != "j4" else {
            "E_M_search": "V3 component-gap topology; two L excluded from gap leases",
            "E_M_strike": "30-step convergence retirement plus native-guidance turn phase",
            "H": "retain the complete J3 high-coverage profile",
            "threat_override": "turn-phase PPO clearing is disabled with a legal <=8 km interceptor track",
        },
        "j41_contract": None if args.variant != "j41" else {
            "E_M_search": "V3 component-gap topology; two L excluded from gap leases",
            "H": "retain the complete J3 high-coverage profile",
            "turn": "audit only; no PPO action override",
            "recovery": "after two-hit ETA, fewer than two active units, <=10 km",
            "topup": "<=10 km and gated by the carried legal target ledger",
            "interception": "post-hoc all-L and dark-assigned-L unique-unit rates",
        },
        "j42_contract": None if args.variant != "j42" else {
            "E_M": "bit-for-bit J4.1 tier contract",
            "H_search": "J4.1 dense rolling coverage with two L excluded from gap leases and PRIOR handoff",
            "H_recovery": "one carried-ledger follow-up, at most two L, <=10 km, after two-hit ETA",
            "H_activity": "only currently reported same-target L count as active for recovery admission",
            "heading": "soft cosine ETA/ranking; no heading rejection",
            "interception": "post-hoc only; no truth feedback",
        },
        "j43_contract": None if args.variant != "j43" else {
            "lifecycle": "completed search route -> strike-ready -> debt attack or legal gap repair",
            "debt": "fresh legal target after conservative two-hit ETA; at most two follow-up L",
            "partial_retry": "a one-L partial follow-up retains the unused one-L budget",
            "feasibility": "remaining lifetime plus turn-aware ETA; no fixed-distance admission cap",
            "height": "record only; no policy feedback and no altitude/maneuver gate",
        },
        "j431_contract": None if args.variant != "j431" else {
            "E_M": "restore J4.2 eligibility; no lifecycle-wide lane protection",
            "boundary": "only an L reaching the public forward boundary becomes strike-ready",
            "debt": "replace sustained-away or life-infeasible commitments without hidden health",
            "budget": "at most two post-primary L per carried target ledger",
            "height": "record only; no policy feedback and no altitude/maneuver gate",
        },
        "baseline": "historical V3 seed2 all20",
        "source_sha256": hashes,
    })

    started = time.monotonic()
    rows, failures = [], {}
    pending = list(MAPS)

    def publish() -> None:
        save(root / "status.json", {
            "status": "running" if pending else "failed" if failures else "complete",
            "completed": len(rows),
            "total": len(MAPS),
            "pending": pending,
            "failures": failures,
            "elapsed_seconds": time.monotonic() - started,
            "updated_at_epoch": time.time(),
        })
        save(root / "partial_results.json", sorted(rows, key=lambda row: MAPS.index(row["map"])))

    publish()
    order = sorted(MAPS, key=lambda name: (0 if name.startswith("H") else 1, name))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_map, root, name, references[name], args.variant, args.seed): name
            for name in order
        }
        for future in as_completed(futures):
            name = futures[future]
            pending.remove(name)
            try:
                rows.append(future.result())
            except BaseException as error:
                failures[name] = repr(error)
            publish()

    changed = [name for name, expected in hashes.items() if digest(ROOT / name) != expected]
    if changed:
        failures["source_changed"] = changed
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
        "lifecycle_finished_routes": sum(
            row.get("lifecycle_finished_routes", 0) for row in rows
        ),
        "lifecycle_strike_ready_transitions": sum(
            row.get("lifecycle_strike_ready_transitions", 0) for row in rows
        ),
        "lifecycle_repair_transitions": sum(
            row.get("lifecycle_repair_transitions", 0) for row in rows
        ),
        "two_hit_debt_assignments": sum(
            row.get("two_hit_debt_assignments", 0) for row in rows
        ),
        "altitude_samples": sum(row.get("altitude_samples", 0) for row in rows),
        "altitude_min_m": min(
            (row["altitude_min_m"] for row in rows), default=None
        ),
        "altitude_max_m": max(
            (row["altitude_max_m"] for row in rows), default=None
        ),
        "altitude_outside_250m_count": sum(
            row.get("altitude_outside_250m_count", 0) for row in rows
        ),
        "altitude_outside_500m_count": sum(
            row.get("altitude_outside_500m_count", 0) for row in rows
        ),
        "final_active_l": sum(row.get("final_active_l", 0) for row in rows),
        "elapsed_seconds": time.monotonic() - started,
    }
    summary["all_l_interception_rate"] = (
        summary["all_l_intercepted"] / summary["all_l_total"]
        if summary["all_l_total"] else None
    )
    summary["dark_assigned_l_interception_rate"] = (
        summary["dark_assigned_l_intercepted"] / summary["dark_assigned_l_total"]
        if summary["dark_assigned_l_total"] else None
    )
    summary["altitude_mean_m"] = (
        sum(row["altitude_mean_m"] * row["altitude_samples"] for row in rows)
        / summary["altitude_samples"]
        if summary["altitude_samples"] else None
    )
    summary["altitude_outside_250m_rate"] = (
        summary["altitude_outside_250m_count"] / summary["altitude_samples"]
        if summary["altitude_samples"] else None
    )
    summary["altitude_outside_500m_rate"] = (
        summary["altitude_outside_500m_count"] / summary["altitude_samples"]
        if summary["altitude_samples"] else None
    )
    save(root / "summary.json", summary)
    write_report(root / "REPORT_ZH.md", rows, summary, args.variant)
    publish()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
