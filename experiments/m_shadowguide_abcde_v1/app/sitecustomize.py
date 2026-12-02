"""Optional, passive full-state trajectory capture for competition-UI.

Python imports ``sitecustomize`` during interpreter startup.  The hook is
strictly dormant unless ``UI_TRAJECTORY_DIR`` is set.  It observes the full
environment return value after reset/step and never changes observations,
actions, rewards, termination, or simulator state.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path


_OUTPUT_DIR = os.environ.get("UI_TRAJECTORY_DIR")


def _snapshot(entities: dict) -> dict:
    fields = ("id", "nameChn", "type", "side", "health", "isVisible", "stage")
    result = {}
    for identifier, data in entities.items():
        item = {name: data.get(name) for name in fields}
        if item["id"] is None:
            item["id"] = int(identifier)
        item["position"] = dict(data.get("position", {}))
        item["pos_ecf"] = dict(data.get("pos_ecf", {}))
        item["velocity_nue"] = dict(data.get("velocity_nue", {}))
        communication = data.get("commRangeInfo") or {}
        item["comm_peers"] = tuple(int(peer) for peer in communication)
        result[identifier] = item
    return result


def _write(env) -> None:
    if getattr(env, "_ui_trajectory_written", False):
        return
    frames = getattr(env, "_ui_trajectory_frames", None)
    if not frames:
        return
    env._ui_trajectory_written = True
    arm = os.environ.get("RSI_ARM", "merged")
    output_dir = Path(_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{arm}.trajectory.jsonl.gz"
    temporary = output.with_suffix(output.suffix + ".tmp")
    map_area = env.engine.profile.imagineProfile.mapArea
    metadata = {
        "record_type": "metadata",
        "format": "competition-ui-trajectory-v1",
        "bounds": [
            float(map_area.lonMin), float(map_area.lonMax),
            float(map_area.latMin), float(map_area.latMax),
        ],
        "resolution": [1920, 1080],
        "frames_per_step": 1,
        "video_fps": 30,
        "sim_step_seconds": 1.0,
        "view": "urban_dual_view_replay",
        "top_view_rotation_deg": 90.0,
        "top_view_has_background": True,
        "policy_arm": arm,
        "source": "contest-cz merged_hp_seed2_20261101 passive capture",
    }
    red_area = env.engine.profile.imagineProfile.redArea
    area = {
        "record_type": "area",
        "red_area": red_area.coordinates,
        "red_area_hm": red_area.coordinatesHM,
    }
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as stream:
        for payload in (metadata, area, *frames):
            stream.write(json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"),
                allow_nan=False,
            ))
            stream.write("\n")
    temporary.replace(output)
    status = {
        "completed": True,
        "trajectory": str(output),
        "frames_written": len(frames),
        "first_step": int(frames[0]["step"]),
        "last_step": int(frames[-1]["step"]),
        "policy_arm": arm,
        "pid": os.getpid(),
    }
    status_path = output.with_suffix(".status.json")
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if _OUTPUT_DIR:
    from envengine.environment.training_env import TrainingEnv

    _original_reset = TrainingEnv.reset
    _original_step = TrainingEnv.step

    def _capture_reset(self, *args, **kwargs):
        observation = _original_reset(self, *args, **kwargs)
        self._ui_trajectory_frames = [{
            "record_type": "frame",
            "step": 0,
            "entities": _snapshot(observation["entities"]),
        }]
        self._ui_trajectory_written = False
        return observation

    def _capture_step(self, *args, **kwargs):
        result = _original_step(self, *args, **kwargs)
        observation, _, done, _ = result
        self._ui_trajectory_frames.append({
            "record_type": "frame",
            "step": int(self.current_step),
            "entities": _snapshot(observation["entities"]),
        })
        max_steps = int(os.environ.get("UI_TRAJECTORY_MAX_STEPS", "3000"))
        if bool(done) or int(self.current_step) >= max_steps:
            _write(self)
        return result

    TrainingEnv.reset = _capture_reset
    TrainingEnv.step = _capture_step
