"""Lightweight legal-observation trace for L-search shadow evaluation."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Mapping


L_ENTITY_TYPE = 21002
DARK_ENTITY_TYPE = 9500


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


class LSearchShadowRecorder:
    """Collect L-local public observations without influencing policy decisions."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.rows: list[dict] = []

    def record(self, observation: dict, task: Mapping | None = None) -> None:
        """Store one isolated L observation; ignore H/M and hidden engine state."""

        if not self.enabled:
            return
        own = observation["self"]
        if int(own["type"]) != L_ENTITY_TYPE:
            return
        position = own["pos"]
        legal_dark_tracks = []
        for raw_id, track in sorted(
            (own.get("detectInfo") or {}).items(), key=lambda item: int(item[0])
        ):
            if int(_field(track, "entity_type", -1)) != DARK_ENTITY_TYPE:
                continue
            point = _field(track, "pos", {})
            legal_dark_tracks.append({
                "target_id": int(_field(track, "entity_id", raw_id)),
                "position": [
                    float(_field(point, "x", 0.0)),
                    float(_field(point, "y", 0.0)),
                    float(_field(point, "z", 0.0)),
                ],
                "detected_step": int(
                    _field(track, "detected_step", _field(track, "step", observation["step"]))
                ),
                "detect_from": int(_field(track, "detect_from", -1)),
            })
        self.rows.append({
            "step": int(observation["step"]),
            "unit_id": int(observation["entity_id"]),
            "position": [
                float(position["x"]),
                float(position["y"]),
                float(position.get("z", 0.0)),
            ],
            # Public local-metre altitude, recorded for audit only.  It is not
            # read by the policy or used to modify PPO lateral manoeuvres.
            "altitude_m": float(position.get("z", 0.0)),
            "task_kind": (task or {}).get("kind"),
            "target_id": (task or {}).get("target_id"),
            "lifecycle_phase": (task or {}).get("l_search_lifecycle_phase"),
            "active": bool(own.get("isVisible", True)) and float(own.get("health", 0.0)) > 0.0,
            "peer_ids": sorted(int(value) for value in (own.get("commRangeInfo") or {})),
            "legal_dark_tracks": legal_dark_tracks,
        })

    def write(
        self,
        path: str | Path,
        *,
        map_name: str,
        seed: int,
        map_bounds: tuple[float, float, float, float],
    ) -> Path | None:
        """Atomically write a compact gzip JSONL trace when shadow mode is enabled."""

        if not self.enabled:
            return None
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        metadata = {
            "record_type": "metadata",
            "format": "l-search-shadow-v1",
            "map": map_name,
            "seed": int(seed),
            "map_bounds": list(map_bounds),
            "input_scope": "isolated L public observation only",
            "fed_back_to_policy": False,
            "altitude_feedback_to_policy": False,
            "altitude_field": "public self.pos.z in local-metre schema",
            "task_phase_timing": "carried task entering the current decision step",
        }
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n")
            for row in sorted(self.rows, key=lambda item: (item["step"], item["unit_id"])):
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(destination)
        return destination
