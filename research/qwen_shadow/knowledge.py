from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence


RULES_PATH = Path(__file__).with_name("knowledge") / "rules_v1.json"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


@dataclass(frozen=True)
class RuleDecision:
    action: int
    reasons: tuple[str, ...]
    urgent_count: int
    terminal_mode: bool


class KnowledgeBase:
    """Versioned, executable motion rules over the legal 85-D actor ABI."""

    def __init__(self, path: Path = RULES_PATH) -> None:
        self.path = path
        self.payload = json.loads(path.read_text(encoding="utf-8"))
        self.version = str(self.payload["knowledge_version"])
        self.sha256 = hashlib.sha256(_canonical(self.payload)).hexdigest()
        contract = self.payload["observation_contract"]
        if contract["actor_dim"] != 85 or contract["max_threats"] != 8:
            raise ValueError("unsupported motion observation contract")

    def prompt(self) -> str:
        rules = "\n".join(
            f"{row['id']}: {row['statement']}" for row in self.payload["rules"]
        )
        return (
            "You are a deterministic cruise-missile lateral-motion classifier. "
            "Use only the supplied legal observation. Choose exactly one action: "
            "0=LEFT, 1=STRAIGHT, 2=RIGHT. Do not explain the answer.\n"
            f"Knowledge version: {self.version}\n{rules}"
        )

    def chunk_prompt(self, horizon: int) -> str:
        if not 1 <= int(horizon) <= 16:
            raise ValueError("horizon must be in [1, 16]")
        rules = "\n".join(
            f"{row['id']}: {row['statement']}" for row in self.payload["rules"]
        )
        return (
            "You are a deterministic cruise-missile lateral-motion policy. "
            "Use only the supplied current legal observation. Predict a short "
            f"sequence of exactly {int(horizon)} actions where 0=LEFT, "
            "1=STRAIGHT, and 2=RIGHT. The first action must satisfy "
            "CURRENT_ALLOWED. Runtime safety gates may interrupt later actions. "
            f"Reply exactly ACT: followed by {int(horizon)} digits and no explanation.\n"
            f"Knowledge version: {self.version}\n{rules}"
        )

    def decide(self, observation: Sequence[float]) -> RuleDecision:
        values = [float(value) for value in observation]
        if len(values) != 85:
            raise ValueError(f"expected 85 features, got {len(values)}")
        gate = self.payload["mission_gate"]
        scales = self.payload["scales"]
        type_values = values[82:85]
        type_slot = max(range(3), key=type_values.__getitem__)
        goal_distance = values[3] * scales["goal_distance_m"]
        elapsed = values[81]
        terminal = bool(
            goal_distance <= gate["terminal_goal_distance_m"][type_slot]
            or elapsed >= gate["late_flight_fraction"]
        )
        risk_scale = gate["terminal_risk_scale"] if terminal else 1.0
        urgent: list[tuple[tuple[float, ...], list[float]]] = []
        for slot in range(8):
            token = values[6 + 9 * slot : 15 + 9 * slot]
            if token[0] <= 0.5:
                continue
            distance = token[1] * scales["threat_distance_m"]
            closing = token[5] * scales["relative_speed_mps"]
            time_to_cpa = token[6] * scales["time_to_cpa_s"]
            cpa_distance = token[7] * scales["threat_distance_m"]
            is_urgent = bool(
                distance <= gate["emergency_distance_m"][type_slot]
                or distance <= gate["engage_distance_m"][type_slot] * risk_scale
                or (
                    closing > 0.0
                    and 0.0
                    <= time_to_cpa
                    <= gate["engage_time_to_cpa_s"][type_slot] * risk_scale
                    and cpa_distance
                    <= gate["engage_cpa_distance_m"][type_slot] * risk_scale
                )
            )
            if is_urgent:
                urgency = min(
                    distance / max(gate["engage_distance_m"][type_slot], 1.0),
                    cpa_distance
                    / max(gate["engage_cpa_distance_m"][type_slot], 1.0),
                )
                # Every ranking term is invariant under a left-right mirror.
                # Quantization prevents tiny floating-point drift from turning
                # an exact geometric tie into an order-dependent policy choice.
                rank = (
                    round(urgency, 8),
                    round(distance, 4),
                    round(cpa_distance, 4),
                    round(time_to_cpa, 6),
                    round(abs(token[2]), 8),
                    round(abs(token[3]), 8),
                    round(token[8], 8),
                )
                urgent.append((rank, token))
        if urgent:
            best_rank = min(item[0] for item in urgent)
            tied = [token for rank, token in urgent if rank == best_rank]
            bearing_sin = math.fsum(float(token[2]) for token in tied)
            if bearing_sin > 0.05:
                action = 2
            elif bearing_sin < -0.05:
                action = 0
            else:
                previous = max(range(3), key=values[78:81].__getitem__)
                if previous in (0, 2):
                    action = previous
                else:
                    goal_error = math.atan2(values[4], values[5])
                    if goal_error > math.radians(gate["recovery_deadband_deg"]):
                        action = 0
                    elif goal_error < -math.radians(gate["recovery_deadband_deg"]):
                        action = 2
                    else:
                        action = 1
            reasons = ("K04_TERMINAL_CONSERVATISM", "K03_EVADE_NEAREST_URGENT") if terminal else ("K03_EVADE_NEAREST_URGENT",)
            return RuleDecision(action, reasons, len(urgent), terminal)

        previous = max(range(3), key=values[78:81].__getitem__)
        goal_error = math.atan2(values[4], values[5])
        if previous in (0, 2) and abs(goal_error) > math.radians(
            gate["recovery_deadband_deg"]
        ):
            action = 0 if goal_error > 0.0 else 2
            return RuleDecision(
                action,
                ("K01_NO_URGENT_THREAT", "K02_RECOVER_TO_GOAL"),
                0,
                terminal,
            )
        return RuleDecision(1, ("K01_NO_URGENT_THREAT",), 0, terminal)

