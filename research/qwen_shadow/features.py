from __future__ import annotations

import math
from typing import Sequence


ACTION_NAMES = ("LEFT", "STRAIGHT", "RIGHT")
TYPE_NAMES = ("H", "M", "L")
SOURCE_NAMES = {0.333: "LOCAL", 0.667: "GROUP", 1.0: "SATELLITE"}


def _source_name(value: float) -> str:
    return min(SOURCE_NAMES.items(), key=lambda item: abs(item[0] - value))[1]


def serialize_observation(observation: Sequence[float]) -> str:
    """Render the legal 85-D ABI as compact, unit-bearing structured text."""

    values = [float(value) for value in observation]
    if len(values) != 85:
        raise ValueError(f"expected 85 features, got {len(values)}")
    type_slot = max(range(3), key=values[82:85].__getitem__)
    previous = max(range(3), key=values[78:81].__getitem__)
    goal_error_deg = math.degrees(math.atan2(values[4], values[5]))
    lines = [
        (
            f"SELF type={TYPE_NAMES[type_slot]} speed_norm={values[0]:.3f} "
            f"heading_sin={values[1]:+.3f} heading_cos={values[2]:+.3f}"
        ),
        (
            f"GOAL distance_m={values[3] * 100000.0:.1f} "
            f"heading_error_deg={goal_error_deg:+.2f}"
        ),
        f"CONTEXT previous={previous}:{ACTION_NAMES[previous]} flight_fraction={values[81]:.4f}",
    ]
    present = 0
    for slot in range(8):
        token = values[6 + 9 * slot : 15 + 9 * slot]
        if token[0] <= 0.5:
            continue
        bearing_deg = math.degrees(math.atan2(token[2], token[3]))
        lines.append(
            (
                f"THREAT slot={slot} source={_source_name(token[8])} "
                f"distance_m={token[1] * 10000.0:.1f} "
                f"bearing_deg={bearing_deg:+.2f} "
                f"relative_speed_mps={token[4] * 500.0:.1f} "
                f"closing_mps={token[5] * 500.0:+.1f} "
                f"time_to_cpa_s={token[6] * 60.0:.2f} "
                f"cpa_distance_m={token[7] * 10000.0:.1f}"
            )
        )
        present += 1
    if not present:
        lines.append("THREATS none")
    lines.append("ANSWER one digit: 0 or 1 or 2")
    return "\n".join(lines)


def serialize_chunk_observation(
    observation: Sequence[float], horizon: int, allowed_actions: Sequence[int]
) -> str:
    """Render the current legal state for a fixed-length ACT prediction."""

    if not 1 <= int(horizon) <= 16:
        raise ValueError("horizon must be in [1, 16]")
    allowed = sorted({int(action) for action in allowed_actions})
    if not allowed or any(action not in (0, 1, 2) for action in allowed):
        raise ValueError("allowed_actions must be a non-empty subset of {0,1,2}")
    lines = serialize_observation(observation).splitlines()
    lines[-1] = f"CURRENT_ALLOWED {','.join(map(str, allowed))}"
    lines.append(
        f"ANSWER exactly ACT: followed by {int(horizon)} digits from 0,1,2"
    )
    return "\n".join(lines)

