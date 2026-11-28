#!/usr/bin/env python3
"""Post-hoc L interception rates from trusted attribution output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


L_TYPE = 21002
DARK_TYPE = 9500


def build_l_interception_audit(attribution: dict) -> dict:
    units = {
        int(row["id"]): row
        for row in attribution["units"]
        if int(row["type"]) == L_TYPE
    }
    intercepted = {
        unit_id
        for unit_id, row in units.items()
        if row.get("terminal_reason") == "intercepted" or row.get("interceptor_hits")
    }
    dark_objectives = [
        row for row in attribution["objectives"] if int(row["type"]) == DARK_TYPE
    ]
    dark_assigned = {
        int(unit_id)
        for row in dark_objectives
        for unit_id in row.get("assigned_unit_ids", [])
        if int(unit_id) in units
    }
    dark_intercepted = dark_assigned & intercepted

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    events = []
    for unit_id in sorted(intercepted):
        row = units[unit_id]
        events.append({
            "unit_id": unit_id,
            "terminal_step": row.get("terminal_step"),
            "terminal_reason": row.get("terminal_reason"),
            "dark_assigned": unit_id in dark_assigned,
            "target_ids": sorted({
                int(item["target_id"])
                for item in row.get("assignments", [])
                if item.get("target_id") is not None
            }),
            "interceptor_hit_count": len(row.get("interceptor_hits", [])),
            "interceptor_hits": row.get("interceptor_hits", []),
        })
    return {
        "status": "complete",
        "scope": "trusted post-hoc attribution only",
        "fed_back_to_policy": False,
        "definitions": {
            "all_l_interception_rate": "unique intercepted L / all deployed L",
            "dark_assigned_l_interception_rate": (
                "unique intercepted L assigned at least once to a dark nest / "
                "unique L assigned at least once to a dark nest"
            ),
            "intercepted": "terminal_reason is intercepted or interceptor_hits is non-empty",
        },
        "all_l": {
            "total": len(units),
            "intercepted": len(intercepted),
            "interception_rate": rate(len(intercepted), len(units)),
            "intercepted_unit_ids": sorted(intercepted),
        },
        "dark_assigned_l": {
            "total": len(dark_assigned),
            "intercepted": len(dark_intercepted),
            "interception_rate": rate(len(dark_intercepted), len(dark_assigned)),
            "assigned_unit_ids": sorted(dark_assigned),
            "intercepted_unit_ids": sorted(dark_intercepted),
        },
        "interceptor_hit_count": sum(
            len(row.get("interceptor_hits", [])) for row in units.values()
        ),
        "events": events,
    }


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attribution", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    attribution = json.loads(args.attribution.read_text(encoding="utf-8"))
    save(args.output, build_l_interception_audit(attribution))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
