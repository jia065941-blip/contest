#!/usr/bin/env python3
"""Replay an L-only legal-observation trace through L Search Skill V1."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

from user_agents.cz_ppo.l_search.coverage_skill import (
    LSearchCoverageSkill,
    LUnitReport,
    LUnitStart,
)
from user_agents.cz_ppo.l_search.track_registry import (
    DarkTrackRegistry,
    LegalDarkTrack,
    LTrackReport,
)
from user_agents.example.common.contracts import Position


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    rank = max(0.0, min(1.0, float(fraction))) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(len(ordered) - 1, lower + 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def load_trace(path: Path) -> tuple[dict, list[dict]]:
    opener = gzip.open if path.suffix == ".gz" else path.open
    with opener(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or rows[0].get("record_type") != "metadata":
        raise ValueError("shadow trace must start with metadata")
    metadata, reports = rows[0], rows[1:]
    if metadata.get("format") != "l-search-shadow-v1":
        raise ValueError("unsupported shadow trace format")
    if metadata.get("fed_back_to_policy") is not False:
        raise ValueError("shadow trace does not prove a no-feedback run")
    return metadata, reports


def communication_components(rows: list[dict]) -> dict[int, tuple[int, ...]]:
    """Build deterministic undirected components from current active L reports."""

    active = {int(row["unit_id"]) for row in rows if row["active"]}
    parent = {unit_id: unit_id for unit_id in active}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first: int, second: int) -> None:
        first, second = find(first), find(second)
        if first == second:
            return
        lower, upper = sorted((first, second))
        parent[upper] = lower

    for row in rows:
        unit_id = int(row["unit_id"])
        if unit_id not in active:
            continue
        for peer_id in row["peer_ids"]:
            peer_id = int(peer_id)
            if peer_id in active:
                union(unit_id, peer_id)
    groups: dict[int, list[int]] = defaultdict(list)
    for unit_id in sorted(active):
        groups[find(unit_id)].append(unit_id)
    component_by_unit = {}
    for members in groups.values():
        key = tuple(sorted(members))
        for unit_id in members:
            component_by_unit[unit_id] = key
    return component_by_unit


def audit(metadata: dict, rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("shadow trace contains no L reports")
    by_step: dict[int, list[dict]] = defaultdict(list)
    first_by_unit = {}
    for row in rows:
        step = int(row["step"])
        unit_id = int(row["unit_id"])
        by_step[step].append(row)
        first_by_unit.setdefault(unit_id, row)
    bounds = tuple(float(value) for value in metadata["map_bounds"])
    if len(bounds) != 4:
        raise ValueError("map_bounds must be x_min, x_max, y_min, y_max")
    x_min, x_max, y_min, y_max = bounds
    polygon = (
        Position(x_min, y_min),
        Position(x_max, y_min),
        Position(x_max, y_max),
        Position(x_min, y_max),
    )
    roster = tuple(
        LUnitStart(
            unit_id,
            Position(*[float(value) for value in first_by_unit[unit_id]["position"]]),
        )
        for unit_id in sorted(first_by_unit)
    )
    skill = LSearchCoverageSkill(polygon, roster)
    track_registry = DarkTrackRegistry()
    component_counts = []
    largest_component_fractions = []
    active_counts = []
    coverage_curve = []
    discoveries: dict[int, dict] = {}
    three_ack_ready_step: dict[int, int] = {}
    previous_step_by_unit = {}
    report_gaps = 0
    zero_ground_footprint_reports = 0
    altitude_values: list[float] = []
    altitude_by_unit: dict[int, list[float]] = defaultdict(list)
    altitude_curve = []

    for step in sorted(by_step):
        step_rows = by_step[step]
        step_altitudes = [
            float(row.get("altitude_m", row["position"][2]))
            for row in step_rows if row["active"]
        ]
        if step_altitudes:
            altitude_values.extend(step_altitudes)
            for row in step_rows:
                if row["active"]:
                    altitude_by_unit[int(row["unit_id"])].append(
                        float(row.get("altitude_m", row["position"][2]))
                    )
            if not altitude_curve or step - altitude_curve[-1]["step"] >= 100:
                altitude_curve.append({
                    "step": step,
                    "samples": len(step_altitudes),
                    "min_m": min(step_altitudes),
                    "mean_m": statistics.fmean(step_altitudes),
                    "p05_m": percentile(step_altitudes, 0.05),
                    "p95_m": percentile(step_altitudes, 0.95),
                    "max_m": max(step_altitudes),
                })
        component_by_unit = communication_components(step_rows)
        component_keys = set(component_by_unit.values())
        active_count = len(component_by_unit)
        active_counts.append(active_count)
        component_counts.append(len(component_keys))
        largest_component_fractions.append(
            max((len(key) for key in component_keys), default=0) / active_count
            if active_count else 0.0
        )
        reports = []
        track_reports = []
        pending_tracks = []
        for row in sorted(step_rows, key=lambda item: int(item["unit_id"])):
            unit_id = int(row["unit_id"])
            if not row["active"]:
                continue
            position = Position(*[float(value) for value in row["position"]])
            zero_ground_footprint_reports += int(abs(position.z) >= 3000.0)
            previous = previous_step_by_unit.get(unit_id)
            report_gaps += int(previous is not None and step != previous + 1)
            previous_step_by_unit[unit_id] = step
            reports.append(
                LUnitReport(unit_id, position, component_by_unit[unit_id], active=True)
            )
            legal_tracks = tuple(
                LegalDarkTrack(
                    target_id=int(track["target_id"]),
                    position=tuple(float(value) for value in track["position"]),
                    detected_step=int(track["detected_step"]),
                    detect_from=int(track["detect_from"]),
                )
                for track in row["legal_dark_tracks"]
            )
            track_reports.append(
                LTrackReport(unit_id, component_by_unit[unit_id], legal_tracks)
            )
            for track in row["legal_dark_tracks"]:
                pending_tracks.append((unit_id, track))
        skill.step(step, reports)
        track_registry.step(step, track_reports)
        snapshot = skill.global_audit_snapshot()
        for observer_id, track in pending_tracks:
            target_id = int(track["target_id"])
            if target_id not in discoveries:
                discoveries[target_id] = {
                    "first_seen_step": step,
                    "observer_id": observer_id,
                    "detect_from": int(track["detect_from"]),
                    "position": track["position"],
                    "coverage_fraction_at_first_seen": snapshot.coverage_fraction,
                }
        known_targets = set(discoveries)
        for component_key in component_keys:
            for target_id in known_targets - set(three_ack_ready_step):
                if len(track_registry.acknowledged_units(component_key, target_id)) >= 3:
                    three_ack_ready_step[target_id] = step
        if not coverage_curve or step - coverage_curve[-1]["step"] >= 100:
            coverage_curve.append({
                "step": step,
                "coverage_fraction": snapshot.coverage_fraction,
                "active_l": active_count,
                "communication_components": len(component_keys),
            })

    final_snapshot = skill.global_audit_snapshot()
    final_step = max(by_step)
    final_active_rows = [row for row in by_step[final_step] if row["active"]]
    final_phase_counts = defaultdict(int)
    for row in final_active_rows:
        final_phase_counts[str(row.get("lifecycle_phase") or "unlabelled")] += 1
    if coverage_curve[-1]["step"] != final_step:
        coverage_curve.append({
            "step": final_step,
            "coverage_fraction": final_snapshot.coverage_fraction,
            "active_l": active_counts[-1],
            "communication_components": component_counts[-1],
        })
    if altitude_values and altitude_curve[-1]["step"] != final_step:
        final_altitudes = [
            float(row.get("altitude_m", row["position"][2]))
            for row in by_step[final_step] if row["active"]
        ]
        if final_altitudes:
            altitude_curve.append({
                "step": final_step,
                "samples": len(final_altitudes),
                "min_m": min(final_altitudes),
                "mean_m": statistics.fmean(final_altitudes),
                "p05_m": percentile(final_altitudes, 0.05),
                "p95_m": percentile(final_altitudes, 0.95),
                "max_m": max(final_altitudes),
            })
    if not altitude_values:
        raise ValueError("shadow trace contains no active L altitude samples")
    outside_250 = sum(abs(value - 2000.0) > 250.0 for value in altitude_values)
    outside_500 = sum(abs(value - 2000.0) > 500.0 for value in altitude_values)
    return {
        "status": "complete",
        "format": "l-search-shadow-audit-v1",
        "source": {
            "map": metadata["map"],
            "seed": metadata["seed"],
            "input_scope": metadata["input_scope"],
            "fed_back_to_policy": metadata["fed_back_to_policy"],
            "first_step": min(by_step),
            "last_step": final_step,
            "report_count": len(rows),
        },
        "route_plan": {
            "roster_size": len(roster),
            "route_units": len(skill.route_unit_ids),
            "lane_count": skill.plan.lane_count,
            "lane_spacing_m": skill.plan.lane_spacing_km * 1000.0,
            "sweep_bearing_degrees": skill.plan.sweep_bearing_degrees,
        },
        "actual_coverage": {
            "covered_cells": len(final_snapshot.covered_cells),
            "eligible_cells": final_snapshot.eligible_cell_count,
            "coverage_fraction": final_snapshot.coverage_fraction,
            "cell_size_m": 750.0,
            "report_gaps": report_gaps,
            "zero_ground_footprint_reports": zero_ground_footprint_reports,
            "curve": coverage_curve,
        },
        "communications": {
            "mean_component_count": statistics.fmean(component_counts),
            "max_component_count": max(component_counts),
            "mean_largest_component_fraction": statistics.fmean(largest_component_fractions),
            "peak_active_l": max(active_counts),
            "final_active_l": active_counts[-1],
            "final_active_lifecycle_phases": dict(sorted(final_phase_counts.items())),
        },
        "flight_altitude": {
            "field": metadata.get(
                "altitude_field", "public self.pos.z in local-metre schema"
            ),
            "fed_back_to_policy": False,
            "nominal_l_altitude_m": 2000.0,
            "sample_count": len(altitude_values),
            "min_m": min(altitude_values),
            "mean_m": statistics.fmean(altitude_values),
            "median_m": statistics.median(altitude_values),
            "p05_m": percentile(altitude_values, 0.05),
            "p95_m": percentile(altitude_values, 0.95),
            "p99_m": percentile(altitude_values, 0.99),
            "max_m": max(altitude_values),
            "mean_abs_error_m": statistics.fmean(
                abs(value - 2000.0) for value in altitude_values
            ),
            "outside_250m_count": outside_250,
            "outside_250m_rate": outside_250 / len(altitude_values),
            "outside_500m_count": outside_500,
            "outside_500m_rate": outside_500 / len(altitude_values),
            "per_unit": {
                str(unit_id): {
                    "samples": len(values),
                    "min_m": min(values),
                    "mean_m": statistics.fmean(values),
                    "max_m": max(values),
                }
                for unit_id, values in sorted(altitude_by_unit.items())
            },
            "curve": altitude_curve,
        },
        "legal_dark_tracks": {
            "unique_targets": len(discoveries),
            "three_ack_ready_targets": len(three_ack_ready_step),
            "three_ack_delay_steps": {
                str(target_id): three_ack_ready_step[target_id] - discoveries[target_id]["first_seen_step"]
                for target_id in sorted(three_ack_ready_step)
            },
            "discoveries": {str(key): value for key, value in sorted(discoveries.items())},
        },
    }


def write_outputs(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    source = result["source"]
    plan = result["route_plan"]
    coverage = result["actual_coverage"]
    comm = result["communications"]
    tracks = result["legal_dark_tracks"]
    altitude = result["flight_altitude"]
    report = f"""# L Search Skill V1 真实轨迹影子审计

- 地图/种子：{source['map']} / {source['seed']}
- 输入边界：{source['input_scope']}
- 回灌策略：{source['fed_back_to_policy']}
- 步范围：{source['first_step']}–{source['last_step']}
- L报告数：{source['report_count']}

## 搜索几何

- L数量：{plan['roster_size']}
- 搜索带：{plan['lane_count']}
- 实际带宽：{plan['lane_spacing_m']:.1f} m
- 扫描方位：{plan['sweep_bearing_degrees']:.1f}°

## 实际覆盖

- 覆盖率：{coverage['coverage_fraction']:.2%}
- 已覆盖/有效网格：{coverage['covered_cells']} / {coverage['eligible_cells']}
- 轨迹报告断点：{coverage['report_gaps']}
- 高度导致水平探测半径为0的报告：{coverage['zero_ground_footprint_reports']}

## 通信与合法发现

- 平均/最大通信分量数：{comm['mean_component_count']:.2f} / {comm['max_component_count']}
- 最大分量平均覆盖L比例：{comm['mean_largest_component_fraction']:.2%}
- 峰值/终局存活L：{comm['peak_active_l']} / {comm['final_active_l']}
- 合法发现暗巢数：{tracks['unique_targets']}
- 至少3个同分量L取得合法轨迹：{tracks['three_ack_ready_targets']} / {tracks['unique_targets']}

## L飞行高度（仅审计，不反馈策略）

- 样本数：{altitude['sample_count']}
- 最小/均值/中位/P95/最大：{altitude['min_m']:.1f} / {altitude['mean_m']:.1f} / {altitude['median_m']:.1f} / {altitude['p95_m']:.1f} / {altitude['max_m']:.1f} m
- 偏离2000 m超过250 m：{altitude['outside_250m_rate']:.2%}
- 偏离2000 m超过500 m：{altitude['outside_500m_rate']:.2%}

该报告仅用L的隔离公开观测生成；覆盖按真实轨迹记账，未向原策略反馈。
"""
    (output_dir / "AUDIT.md").write_text(report, encoding="utf-8")
    (output_dir / "altitude_audit.json").write_text(
        json.dumps(result["flight_altitude"], ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    metadata, rows = load_trace(args.trace)
    result = audit(metadata, rows)
    write_outputs(result, args.output_dir)
    print(json.dumps({
        "status": result["status"],
        "coverage_fraction": result["actual_coverage"]["coverage_fraction"],
        "unique_dark_tracks": result["legal_dark_tracks"]["unique_targets"],
        "output_dir": str(args.output_dir.resolve()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
