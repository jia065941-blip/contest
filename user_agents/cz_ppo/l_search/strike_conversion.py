"""Legal-observation L-only dark-nest strike conversion.

This module closes the gap between a component-local legal discovery and an
executable L attack.  It never reads objective truth or target health.  A
follow-up wave is admitted from a legal post-ETA survival observation, or from
own-track evidence that fewer than two original commitments remain feasible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import acos, ceil, cos, hypot, isfinite, pi, radians, sin
from typing import Callable, Mapping


DARK_ENTITY_TYPE = 9500
L_SPEED_MPS = 100.0


@dataclass(frozen=True)
class StrikeAssignment:
    unit_key: str
    target_id: int
    target_ref: str
    wave: str
    distance_m: float
    eta_steps: int
    borrowed_search_keeper: bool = False


@dataclass(frozen=True)
class CommitmentRelease:
    unit_key: str
    target_id: int
    reason: str
    confirmation_step: int


@dataclass
class TargetStrikeState:
    target_id: int
    first_seen_step: int
    last_seen_step: int
    position: tuple[float, float, float]
    assigned_keys: set[str] = field(default_factory=set)
    dispatches: list[dict] = field(default_factory=list)
    expected_two_hit_step: int | None = None
    alive_confirmation_step: int | None = None
    topup_sent: bool = False
    recovery_sent: bool = False
    ineffective_keys: set[str] = field(default_factory=set)
    progress_by_key: dict[str, dict] = field(default_factory=dict)


class LStrikeConversionSkill:
    """Convert legal dark tracks into ETA-gated L strike waves.

    One instance belongs to one runtime communication-group object.  It may use
    only the reports and tracks already legal inside that group.  Missing or
    stale tracks never imply target destruction.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        primary_size: int = 3,
        maximum_total: int = 5,
        arrival_grace_steps: int = 35,
        minimum_remaining_steps: int = 60,
        travel_time_factor: float = 1.0,
        remaining_reserve_steps: int = 0,
        recovery_enabled: bool = False,
        recovery_maximum_total: int = 9,
        retry_empty_topup: bool = False,
        turn_aware: bool = False,
        progress_recovery_enabled: bool = False,
        scarcity_priority: bool = False,
        primary_wave_priority: bool = False,
        soft_heading: bool = False,
        recovery_guardrails: bool = False,
        sustained_away_progress: bool = False,
        progress_window_steps: int = 60,
        progress_min_delta_m: float = 500.0,
        progress_away_step_delta_m: float = 5.0,
        progress_terminal_radius_m: float = 1000.0,
        heading_cosine_minimum: float = -0.10,
        borrowed_heading_cosine_minimum: float = 0.50,
        borrowed_max_distance_m: float = 12_000.0,
        recovery_max_distance_m: float = 10_000.0,
        followup_max_distance_m: float | None = None,
        minimum_active_for_recovery: int | None = None,
        recovery_not_before_two_hit: bool = False,
        reported_active_for_recovery: bool = False,
        single_followup_wave: bool = False,
        maximum_followup_size: int | None = None,
        two_hit_debt_enabled: bool = False,
        debt_followup_budget: int = 2,
        dynamic_followup_feasibility: bool = False,
        debt_commitment_replacement: bool = False,
        deferred_primary_keys: frozenset[str] = frozenset(),
        post_thrust_classifier: bool = False,
        post_thrust_soft_classifier: bool = False,
        effective_commitment_classifier: bool = False,
        approach_confirmation_enabled: bool = False,
        approach_confirmation_window_steps: int = 20,
        approach_confirmation_min_progress_m: float = 250.0,
        post_thrust_followup_gate: bool = False,
        post_thrust_followup_heading_minimum: float = 0.25,
        maximum_turn_allowance_steps: int = 60,
        distance_fn: Callable[[list[float], list[float]], float] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.primary_size = int(primary_size)
        self.maximum_total = int(maximum_total)
        self.arrival_grace_steps = int(arrival_grace_steps)
        self.minimum_remaining_steps = int(minimum_remaining_steps)
        self.travel_time_factor = float(travel_time_factor)
        self.remaining_reserve_steps = int(remaining_reserve_steps)
        self.recovery_enabled = bool(recovery_enabled)
        self.recovery_maximum_total = int(recovery_maximum_total)
        self.retry_empty_topup = bool(retry_empty_topup)
        self.turn_aware = bool(turn_aware)
        self.progress_recovery_enabled = bool(progress_recovery_enabled)
        self.scarcity_priority = bool(scarcity_priority)
        self.primary_wave_priority = bool(primary_wave_priority)
        self.soft_heading = bool(soft_heading)
        self.recovery_guardrails = bool(recovery_guardrails)
        self.sustained_away_progress = bool(sustained_away_progress)
        self.progress_window_steps = max(
            120 if self.sustained_away_progress else 1,
            int(progress_window_steps),
        )
        self.progress_min_delta_m = float(progress_min_delta_m)
        self.progress_away_step_delta_m = float(progress_away_step_delta_m)
        self.progress_terminal_radius_m = float(progress_terminal_radius_m)
        self.heading_cosine_minimum = float(heading_cosine_minimum)
        self.borrowed_heading_cosine_minimum = float(borrowed_heading_cosine_minimum)
        self.borrowed_max_distance_m = float(borrowed_max_distance_m)
        self.recovery_max_distance_m = float(recovery_max_distance_m)
        self.followup_max_distance_m = (
            None if followup_max_distance_m is None else float(followup_max_distance_m)
        )
        self.minimum_active_for_recovery = (
            self.primary_size
            if minimum_active_for_recovery is None
            else int(minimum_active_for_recovery)
        )
        self.recovery_not_before_two_hit = bool(recovery_not_before_two_hit)
        self.reported_active_for_recovery = bool(reported_active_for_recovery)
        self.single_followup_wave = bool(single_followup_wave)
        self.maximum_followup_size = (
            None if maximum_followup_size is None else int(maximum_followup_size)
        )
        self.two_hit_debt_enabled = bool(two_hit_debt_enabled)
        self.debt_followup_budget = int(debt_followup_budget)
        self.dynamic_followup_feasibility = bool(dynamic_followup_feasibility)
        self.debt_commitment_replacement = bool(debt_commitment_replacement)
        self.deferred_primary_keys = frozenset(str(key) for key in deferred_primary_keys)
        self.post_thrust_classifier = bool(post_thrust_classifier)
        self.post_thrust_soft_classifier = bool(post_thrust_soft_classifier)
        self.effective_commitment_classifier = bool(effective_commitment_classifier)
        self.approach_confirmation_enabled = bool(approach_confirmation_enabled)
        self.approach_confirmation_window_steps = max(
            15, min(30, int(approach_confirmation_window_steps))
        )
        self.approach_confirmation_min_progress_m = float(
            approach_confirmation_min_progress_m
        )
        self.post_thrust_followup_gate = bool(post_thrust_followup_gate)
        self.post_thrust_followup_heading_minimum = float(
            post_thrust_followup_heading_minimum
        )
        if self.post_thrust_classifier and self.post_thrust_soft_classifier:
            raise ValueError("hard and soft post-thrust classifiers are mutually exclusive")
        self.maximum_turn_allowance_steps = int(maximum_turn_allowance_steps)
        self.distance_fn = distance_fn
        if self.travel_time_factor < 1.0 or self.remaining_reserve_steps < 0:
            raise ValueError("strike feasibility margins must be non-negative and conservative")
        if not 2 <= self.primary_size <= self.maximum_total:
            raise ValueError("strike conversion requires 2 <= primary_size <= maximum_total")
        if not 1 <= self.minimum_active_for_recovery <= self.primary_size:
            raise ValueError("minimum_active_for_recovery must be within the primary wave")
        if self.maximum_followup_size is not None and self.maximum_followup_size < 1:
            raise ValueError("maximum_followup_size must be positive")
        if self.debt_followup_budget < 1:
            raise ValueError("debt_followup_budget must be positive")
        self.targets: dict[int, TargetStrikeState] = {}
        self.metrics = {
            "calls": 0,
            "legal_targets": 0,
            "observed_existing_bindings": 0,
            "primary_assignments": 0,
            "topup_assignments": 0,
            "alive_confirmations": 0,
            "insufficient_candidates": 0,
            "knowledge_merges": 0,
            "recovery_assignments": 0,
            "search_keeper_borrows": 0,
            "turn_rejections": 0,
            "borrow_distance_rejections": 0,
            "recovery_distance_rejections": 0,
            "topup_distance_rejections": 0,
            "calibrated_range_rejections": 0,
            "calibrated_reverse_rejections": 0,
            "phase_powered_deadline_rejections": 0,
            "phase_coast_distance_rejections": 0,
            "phase_coast_heading_rejections": 0,
            "phase_coast_unknown_heading_rejections": 0,
            "phase_soft_powered_turn_deprioritizations": 0,
            "phase_soft_coast_deprioritizations": 0,
            "effective_powered_late_deprioritizations": 0,
            "effective_heading_deprioritizations": 0,
            "approach_confirmation_checks": 0,
            "approach_confirmation_passes": 0,
            "approach_confirmation_retirements": 0,
            "followup_gate_distance_rejections": 0,
            "followup_gate_heading_rejections": 0,
            "followup_gate_unknown_heading_rejections": 0,
            "progress_checks": 0,
            "progress_retirements": 0,
            "deadline_retirements": 0,
            "two_hit_debt_checks": 0,
            "two_hit_debt_retry_calls": 0,
            "two_hit_debt_assignments": 0,
            "two_hit_debt_budget_exhausted": 0,
            "two_hit_debt_failed_commitment_replacements": 0,
            "two_hit_debt_confirmed_survival_topups": 0,
            "releasable_commitment_queries": 0,
            "releasable_commitments": 0,
        }

    def merge_knowledge(self, reports: Mapping[str, Mapping]) -> None:
        """Merge ledgers physically carried by members of this component.

        Knowledge is copied into each L task after a decision.  When components
        split or rejoin, only current members can contribute their carried
        ledger; no episode-global decision state is consulted.
        """

        for report in reports.values():
            knowledge = (report.get("task") or {}).get("l_strike_knowledge") or {}
            for raw_target_id, row in knowledge.items():
                target_id = int(raw_target_id)
                position = tuple(float(value) for value in row["position"])
                state = self.targets.get(target_id)
                if state is None:
                    state = TargetStrikeState(
                        target_id=target_id,
                        first_seen_step=int(row["first_seen_step"]),
                        last_seen_step=int(row["last_seen_step"]),
                        position=position,
                    )
                    self.targets[target_id] = state
                else:
                    state.first_seen_step = min(state.first_seen_step, int(row["first_seen_step"]))
                    if int(row["last_seen_step"]) >= state.last_seen_step:
                        state.last_seen_step = int(row["last_seen_step"])
                        state.position = position
                state.assigned_keys.update(str(key) for key in row.get("assigned_keys", []))
                known = {
                    (int(item["step"]), str(item["unit_key"]), str(item["wave"]))
                    for item in state.dispatches
                }
                for item in row.get("dispatches", []):
                    identity = (int(item["step"]), str(item["unit_key"]), str(item["wave"]))
                    if identity not in known:
                        state.dispatches.append({
                            "step": identity[0],
                            "unit_key": identity[1],
                            "wave": identity[2],
                            "distance_m": float(item["distance_m"]),
                            "eta_steps": int(item["eta_steps"]),
                            "borrowed_search_keeper": bool(
                                item.get("borrowed_search_keeper", False)
                            ),
                        })
                        known.add(identity)
                state.topup_sent = state.topup_sent or bool(row.get("topup_sent", False))
                state.recovery_sent = state.recovery_sent or bool(
                    row.get("recovery_sent", False)
                ) or any(
                    str(item.get("wave")) == "recovery"
                    for item in row.get("dispatches", [])
                )
                state.ineffective_keys.update(
                    str(key) for key in row.get("ineffective_keys", [])
                )
                for key, progress in row.get("progress_by_key", {}).items():
                    existing = state.progress_by_key.get(str(key))
                    if existing is None or int(progress.get("last_step", -1)) >= int(
                        existing.get("last_step", -1)
                    ):
                        state.progress_by_key[str(key)] = {
                            "dispatch_step": int(progress.get(
                                "dispatch_step", progress.get("last_progress_step", 0)
                            )),
                            "initial_distance_m": float(progress.get(
                                "initial_distance_m", progress["best_distance_m"]
                            )),
                            "best_distance_m": float(progress["best_distance_m"]),
                            "last_progress_step": int(progress["last_progress_step"]),
                            "last_step": int(progress["last_step"]),
                            "last_distance_m": float(progress["last_distance_m"]),
                            "retired_reason": progress.get("retired_reason"),
                            "away_start_step": progress.get("away_start_step"),
                            "away_start_distance_m": progress.get(
                                "away_start_distance_m"
                            ),
                            "away_samples": int(progress.get("away_samples", 0)),
                            "approach_confirmation_checked": bool(
                                progress.get("approach_confirmation_checked", False)
                            ),
                            "approach_confirmation_step": progress.get(
                                "approach_confirmation_step"
                            ),
                        }
                confirmation = row.get("alive_confirmation_step")
                if confirmation is not None:
                    state.alive_confirmation_step = max(
                        state.alive_confirmation_step or -1, int(confirmation)
                    )
                self._refresh_expected_two_hit(state)
                self.metrics["knowledge_merges"] += 1

    def export_knowledge(self) -> dict:
        return {
            str(target_id): {
                "first_seen_step": state.first_seen_step,
                "last_seen_step": state.last_seen_step,
                "position": list(state.position),
                "assigned_keys": sorted(state.assigned_keys),
                "dispatches": list(state.dispatches),
                "topup_sent": state.topup_sent,
                "recovery_sent": state.recovery_sent,
                "alive_confirmation_step": state.alive_confirmation_step,
                "ineffective_keys": sorted(state.ineffective_keys),
                "progress_by_key": {
                    key: dict(value)
                    for key, value in sorted(state.progress_by_key.items())
                },
            }
            for target_id, state in sorted(self.targets.items())
        }

    def _distance(self, first, second) -> float:
        if self.distance_fn is not None:
            return float(self.distance_fn(list(first[:2]), list(second[:2])))
        return hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))

    def _observe_targets(self, step: int, targets: Mapping[int, Mapping]) -> None:
        for target_id, row in targets.items():
            if int(row.get("type", -1)) != DARK_ENTITY_TYPE:
                continue
            position = tuple(float(value) for value in row["position"])
            observed_step = min(int(step), int(row.get("observed_step", step)))
            state = self.targets.get(int(target_id))
            if state is None:
                self.targets[int(target_id)] = TargetStrikeState(
                    target_id=int(target_id),
                    first_seen_step=observed_step,
                    last_seen_step=observed_step,
                    position=position,
                )
            elif observed_step >= state.last_seen_step:
                state.last_seen_step = observed_step
                state.position = position

    def _observe_bindings(self, step: int, reports: Mapping[str, Mapping]) -> None:
        for key, report in reports.items():
            if not key.startswith("L"):
                continue
            target_id = (report.get("task") or {}).get("target_id")
            state = self.targets.get(target_id)
            if state is None or key in state.assigned_keys:
                continue
            distance = self._distance(report["position"], state.position)
            eta = int(ceil(distance / L_SPEED_MPS))
            state.assigned_keys.add(key)
            state.dispatches.append({
                "step": int(step),
                "unit_key": key,
                "wave": "existing",
                "distance_m": distance,
                "eta_steps": eta,
                "borrowed_search_keeper": False,
            })
            state.progress_by_key.setdefault(key, {
                "dispatch_step": int(step),
                "initial_distance_m": distance,
                "best_distance_m": distance,
                "last_progress_step": int(step),
                "last_step": int(step),
                "last_distance_m": distance,
                "retired_reason": None,
                "away_start_step": None,
                "away_start_distance_m": None,
                "away_samples": 0,
                "approach_confirmation_checked": False,
                "approach_confirmation_step": None,
            })
            self.metrics["observed_existing_bindings"] += 1
            self._refresh_expected_two_hit(state)

    @staticmethod
    def _active_assigned_keys(state: TargetStrikeState) -> set[str]:
        return state.assigned_keys - state.ineffective_keys

    @staticmethod
    def _followup_count(state: TargetStrikeState) -> int:
        """Count the bounded post-primary commitment budget already consumed."""

        return sum(
            str(row.get("wave")) in {"topup", "recovery"}
            for row in state.dispatches
        )

    @staticmethod
    def _local_heading_cosine(report: Mapping, target_position) -> float | None:
        """Return the legal own-track heading cosine in the local tangent plane."""

        velocity = report.get("velocity")
        if velocity is None or len(velocity) < 3:
            return None
        lon, lat = float(report["position"][0]), float(report["position"][1])
        target_lon, target_lat = float(target_position[0]), float(target_position[1])
        longitude, latitude = radians(lon), radians(lat)
        vx, vy, vz = (float(velocity[index]) for index in range(3))
        east = -sin(longitude) * vx + cos(longitude) * vy
        north = (
            -sin(latitude) * cos(longitude) * vx
            - sin(latitude) * sin(longitude) * vy
            + cos(latitude) * vz
        )
        target_east = radians(target_lon - lon) * 6_378_137.0 * cos(latitude)
        target_north = radians(target_lat - lat) * 6_378_137.0
        speed = hypot(east, north)
        target_norm = hypot(target_east, target_north)
        if speed < 1e-6 or target_norm < 1e-6:
            return None
        return max(-1.0, min(1.0, (east * target_east + north * target_north) / (
            speed * target_norm
        )))

    def _candidate_geometry(
        self, step, state, key, report, protected_keys, wave: str | None = None
    ):
        distance = self._distance(report["position"], state.position)
        straight_eta = int(ceil(distance / L_SPEED_MPS))
        borrowed = key in protected_keys
        heading_cosine = self._local_heading_cosine(report, state.position)
        turn_allowance = 0
        if self.turn_aware and heading_cosine is not None:
            minimum = (
                self.borrowed_heading_cosine_minimum
                if borrowed else self.heading_cosine_minimum
            )
            if not self.soft_heading and heading_cosine < minimum:
                self.metrics["turn_rejections"] += 1
                return None
            angle = acos(heading_cosine)
            turn_allowance = int(ceil(
                self.maximum_turn_allowance_steps * angle / pi
            ))
        if self.turn_aware and borrowed and distance > self.borrowed_max_distance_m:
            self.metrics["borrow_distance_rejections"] += 1
            return None
        eta = straight_eta + turn_allowance
        phase_rank = 0.0
        if self.post_thrust_classifier:
            if 600 <= int(step) < 700:
                if int(step) + eta + self.arrival_grace_steps > 700:
                    self.metrics["phase_powered_deadline_rejections"] += 1
                    return None
            elif int(step) >= 700:
                if heading_cosine is None:
                    self.metrics["phase_coast_unknown_heading_rejections"] += 1
                    return None
                if heading_cosine < 0.0:
                    self.metrics["phase_coast_heading_rejections"] += 1
                    return None
                maximum_distance = (
                    10_000.0 if int(step) < 850
                    else 5_000.0 if int(step) < 950
                    else 3_000.0
                )
                if distance > maximum_distance:
                    self.metrics["phase_coast_distance_rejections"] += 1
                    return None
        elif self.post_thrust_soft_classifier:
            # V2 never turns a legal, lifetime-feasible candidate into an
            # empty dispatch.  It only consumes the most controllable
            # candidate first, while preserving the frozen prior handoff.
            if self.effective_commitment_classifier and int(step) < 700:
                # V2C ranks an assignment as an effective commitment only
                # after accounting for both its major turn and its nominal
                # arrival.  This remains a soft order: when no powered-phase
                # completion exists, the least-late legal candidate is still
                # dispatched rather than silently dropping the target.
                completion_lateness = max(
                    0, int(step) + eta + self.arrival_grace_steps - 700
                )
                heading_penalty = (
                    0.5 if heading_cosine is None
                    else max(0.0, (1.0 - heading_cosine) / 2.0)
                )
                phase_rank = heading_penalty
                if completion_lateness:
                    phase_rank += 100.0 + float(completion_lateness) / 60.0
                    self.metrics["effective_powered_late_deprioritizations"] += 1
                if heading_penalty:
                    self.metrics["effective_heading_deprioritizations"] += 1
            elif 600 <= int(step) < 700:
                turn_lateness = max(0, int(step) + turn_allowance - 700)
                if turn_lateness:
                    self.metrics["phase_soft_powered_turn_deprioritizations"] += 1
                phase_rank = float(turn_lateness) / 60.0
            elif int(step) >= 700:
                maximum_distance = (
                    10_000.0 if int(step) < 850
                    else 5_000.0 if int(step) < 950
                    else 3_000.0
                )
                heading_penalty = (
                    0.5 if heading_cosine is None
                    else (
                        max(0.0, 0.5 - heading_cosine) * 2.0
                        if self.effective_commitment_classifier
                        else max(0.0, -heading_cosine) * 4.0
                    )
                )
                distance_penalty = max(0.0, distance - maximum_distance) / maximum_distance
                phase_rank = heading_penalty + distance_penalty
                if phase_rank > 0.0:
                    self.metrics["phase_soft_coast_deprioritizations"] += 1
                    if self.effective_commitment_classifier and heading_penalty:
                        self.metrics["effective_heading_deprioritizations"] += 1
        if (
            self.post_thrust_followup_gate
            and wave in {"topup", "recovery"}
            and int(step) >= 700
        ):
            maximum_distance = (
                10_000.0 if int(step) < 850
                else 5_000.0 if int(step) < 950
                else 3_000.0
            )
            if distance > maximum_distance:
                self.metrics["followup_gate_distance_rejections"] += 1
                return None
            if heading_cosine is None:
                self.metrics["followup_gate_unknown_heading_rejections"] += 1
                return None
            if heading_cosine < self.post_thrust_followup_heading_minimum:
                self.metrics["followup_gate_heading_rejections"] += 1
                return None
        flight = report.get("ultra_flight_budget") or {}
        if flight.get("calibrated_frontier"):
            if distance > float(flight.get("remaining_range_m", 0.0)):
                self.metrics["calibrated_range_rejections"] += 1
                return None
            if (heading_cosine is not None and heading_cosine < 0.0
                    and not flight.get("reverse_reachable", False)):
                self.metrics["calibrated_reverse_rejections"] += 1
                return None
        remaining = int(report.get("remaining_life_s", 0))
        required = int(ceil(eta * self.travel_time_factor)) + self.remaining_reserve_steps
        if not isfinite(distance) or required + self.arrival_grace_steps >= remaining:
            return None
        slack = remaining - required - self.arrival_grace_steps
        return borrowed, distance, key, eta, slack, heading_cosine, phase_rank

    def _observe_progress(self, step: int, reports: Mapping[str, Mapping]) -> None:
        if not self.progress_recovery_enabled:
            return
        for state in self.targets.values():
            fresh_alive_track = state.last_seen_step >= int(step) - 5
            for key in sorted(self._active_assigned_keys(state)):
                report = reports.get(key)
                if report is None:
                    continue
                task = report.get("task") or {}
                if task.get("target_id") != state.target_id:
                    continue
                distance = self._distance(report["position"], state.position)
                progress = state.progress_by_key.setdefault(key, {
                    "dispatch_step": int(step),
                    "initial_distance_m": distance,
                    "best_distance_m": distance,
                    "last_progress_step": int(step),
                    "last_step": int(step),
                    "last_distance_m": distance,
                    "retired_reason": None,
                    "away_start_step": None,
                    "away_start_distance_m": None,
                    "away_samples": 0,
                    "approach_confirmation_checked": False,
                    "approach_confirmation_step": None,
                })
                self.metrics["progress_checks"] += 1
                previous_step = int(progress["last_step"])
                previous_distance = float(progress["last_distance_m"])
                if distance <= float(progress["best_distance_m"]) - self.progress_min_delta_m:
                    progress["best_distance_m"] = distance
                    progress["last_progress_step"] = int(step)
                else:
                    progress["best_distance_m"] = min(
                        float(progress["best_distance_m"]), distance
                    )
                progress["last_step"] = int(step)
                progress["last_distance_m"] = distance
                if (
                    self.approach_confirmation_enabled
                    and int(step) < 700
                    and not progress.get("approach_confirmation_checked", False)
                    and int(step) - int(progress.get("dispatch_step", step))
                    >= self.approach_confirmation_window_steps
                ):
                    progress["approach_confirmation_checked"] = True
                    progress["approach_confirmation_step"] = int(step)
                    self.metrics["approach_confirmation_checks"] += 1
                    improvement = (
                        float(progress.get("initial_distance_m", distance))
                        - float(progress["best_distance_m"])
                    )
                    if improvement < self.approach_confirmation_min_progress_m:
                        state.ineffective_keys.add(key)
                        progress["retired_reason"] = "no_effective_approach"
                        self.metrics["approach_confirmation_retirements"] += 1
                        self.metrics["progress_retirements"] += 1
                        continue
                    self.metrics["approach_confirmation_passes"] += 1
                moving_away = (
                    int(step) > previous_step
                    and int(step) - previous_step <= 5
                    and distance >= previous_distance + self.progress_away_step_delta_m
                )
                if moving_away:
                    if progress.get("away_start_step") is None:
                        progress["away_start_step"] = previous_step
                        progress["away_start_distance_m"] = previous_distance
                        progress["away_samples"] = 1
                    else:
                        progress["away_samples"] = int(progress.get("away_samples", 0)) + 1
                else:
                    progress["away_start_step"] = None
                    progress["away_start_distance_m"] = None
                    progress["away_samples"] = 0
                remaining = int(report.get("remaining_life_s", 0))
                eta = int(ceil(distance / L_SPEED_MPS))
                if self.sustained_away_progress:
                    away_start_step = progress.get("away_start_step")
                    away_start_distance = progress.get("away_start_distance_m")
                    stalled = (
                        (fresh_alive_track or self.debt_commitment_replacement)
                        and distance > self.progress_terminal_radius_m
                        and away_start_step is not None
                        and away_start_distance is not None
                        and int(step) - int(away_start_step) >= self.progress_window_steps
                        and distance - float(away_start_distance) >= self.progress_min_delta_m
                    )
                else:
                    stalled = (
                        (fresh_alive_track or self.debt_commitment_replacement)
                        and distance > self.progress_terminal_radius_m
                        and int(step) - int(progress["last_progress_step"])
                        >= self.progress_window_steps
                    )
                infeasible = (
                    (fresh_alive_track or self.debt_commitment_replacement)
                    and eta + self.arrival_grace_steps >= remaining
                )
                if stalled or infeasible:
                    state.ineffective_keys.add(key)
                    progress["retired_reason"] = (
                        "sustained_away" if stalled and self.sustained_away_progress
                        else "stalled" if stalled
                        else "life_infeasible"
                    )
                    self.metrics["progress_retirements"] += 1

            if not fresh_alive_track:
                continue
            if self.sustained_away_progress:
                # J3 requires observed sustained divergence.  A nominal ETA
                # passing while the unit is flat or still approaching is not
                # sufficient evidence to replace it.
                continue
            # A still-observed target proves that every nominal arrival whose
            # conservative deadline has passed did not finish the target.  It
            # may therefore be replaced without reading hidden target health.
            for dispatch in state.dispatches:
                key = str(dispatch["unit_key"])
                if key in state.ineffective_keys:
                    continue
                deadline = (
                    int(dispatch["step"])
                    + int(ceil(int(dispatch["eta_steps"]) * self.travel_time_factor))
                    + self.arrival_grace_steps
                )
                if int(step) >= deadline:
                    state.ineffective_keys.add(key)
                    progress = state.progress_by_key.get(key)
                    if progress is not None:
                        progress["retired_reason"] = "arrival_deadline_alive"
                    self.metrics["deadline_retirements"] += 1

    def _refresh_expected_two_hit(self, state: TargetStrikeState) -> None:
        arrivals = sorted(
            int(row["step"]) + int(row["eta_steps"])
            for row in state.dispatches
        )
        if len(arrivals) >= 2:
            state.expected_two_hit_step = arrivals[1] + self.arrival_grace_steps

    def _candidates(
        self,
        step: int,
        state: TargetStrikeState,
        reports: Mapping[str, Mapping],
        protected_keys: frozenset[str],
        borrowable_keys: frozenset[str],
        used: set[str],
        wave: str | None = None,
    ) -> list[tuple[bool, float, str, int, int, float | None, float]]:
        rows = []
        for key, report in reports.items():
            task = report.get("task") or {}
            remaining = int(report.get("remaining_life_s", 0))
            if (
                not key.startswith("L")
                or key in used
                or (key in protected_keys and key not in borrowable_keys)
                or key in state.assigned_keys
                or task.get("target_id") is not None
                or task.get("kind") != "search"
                or remaining < self.minimum_remaining_steps
            ):
                continue
            geometry = self._candidate_geometry(
                step, state, key, report, protected_keys, wave
            )
            if geometry is None:
                continue
            if (
                wave == "recovery"
                and self.recovery_guardrails
                and not self.dynamic_followup_feasibility
                and geometry[1] > self.recovery_max_distance_m
            ):
                self.metrics["recovery_distance_rejections"] += 1
                continue
            if (
                wave == "topup"
                and self.followup_max_distance_m is not None
                and not self.dynamic_followup_feasibility
                and geometry[1] > self.followup_max_distance_m
            ):
                self.metrics["topup_distance_rejections"] += 1
                continue
            rows.append(geometry)
        # Consume ordinary free searchers before borrowing a lane keeper.
        rows.sort(key=lambda row: (
            row[2] in self.deferred_primary_keys,
            row[0],
            row[6],
            row[3],
            -(row[5] if row[5] is not None else -1.0) if self.soft_heading else 0.0,
            row[1],
            row[2],
        ))
        return rows

    def _followup_eligible_step(self, state: TargetStrikeState) -> int:
        window = self.progress_window_steps if self.sustained_away_progress else 60
        window_step = min(int(row["step"]) for row in state.dispatches) + window
        if self.sustained_away_progress:
            return max(int(state.expected_two_hit_step), window_step)
        return min(int(state.expected_two_hit_step), window_step)

    def _wave_need(self, step, state, reports):
        if not hasattr(self, "j15_end"):
            return self._j15_native_need(step, state, reports)
        from ..j15_quota import quota
        return quota(type(self)._j15_native_need, self, step, state, reports,
                     "lateFour", self.j15_end)

    def _j15_native_need(
        self,
        step: int,
        state: TargetStrikeState,
        reports: Mapping[str, Mapping],
    ):
        active_keys = self._active_assigned_keys(state)
        if self.reported_active_for_recovery:
            active_keys = {
                key for key in active_keys
                if key in reports
                and (reports[key].get("task") or {}).get("target_id") == state.target_id
            }
        active_count = len(active_keys)
        recovery_ready = (
            not self.recovery_not_before_two_hit
            or (
                state.expected_two_hit_step is not None
                and int(step) >= int(state.expected_two_hit_step)
            )
        )
        initial_missing = max(0, self.primary_size - len(state.assigned_keys))
        if initial_missing:
            return "primary", initial_missing
        if self.two_hit_debt_enabled:
            # Either a legal target observation after the conservative second
            # arrival, or own-track evidence that fewer than two commitments
            # remain feasible, keeps the obligation open.  Fill a bounded two-L
            # budget across calls; a one-unit partial dispatch must not consume
            # the entire closure opportunity.
            self.metrics["two_hit_debt_checks"] += 1
            if state.expected_two_hit_step is None:
                return None, 0
            consumed = self._followup_count(state)
            remaining_budget = max(0, self.debt_followup_budget - consumed)
            if remaining_budget <= 0:
                self.metrics["two_hit_debt_budget_exhausted"] += 1
                return None, 0
            if consumed:
                self.metrics["two_hit_debt_retry_calls"] += 1
            confirmed_survival = (
                int(step) >= int(state.expected_two_hit_step)
                and state.last_seen_step >= int(state.expected_two_hit_step)
            )
            failed_commitment_need = max(0, 2 - active_count)
            if not confirmed_survival and not (
                self.debt_commitment_replacement and failed_commitment_need
            ):
                return None, 0
            if confirmed_survival:
                self.metrics["two_hit_debt_confirmed_survival_topups"] += 1
                need = remaining_budget
            else:
                self.metrics["two_hit_debt_failed_commitment_replacements"] += 1
                need = min(remaining_budget, failed_commitment_need)
            return "topup", need
        if self.single_followup_wave and (state.recovery_sent or state.topup_sent):
            return None, 0
        if (
            self.progress_recovery_enabled
            and not (self.recovery_guardrails and state.recovery_sent)
            and active_count < self.minimum_active_for_recovery
            and recovery_ready
            and state.last_seen_step >= int(step) - 5
            and len(state.assigned_keys) < self.recovery_maximum_total
        ):
            return "recovery", min(
                2 if self.recovery_guardrails else self.minimum_active_for_recovery - active_count,
                self.minimum_active_for_recovery - active_count,
                self.recovery_maximum_total - len(state.assigned_keys),
            )
        if (
            not state.topup_sent
            and state.expected_two_hit_step is not None
            and int(step) >= self._followup_eligible_step(state)
            and state.last_seen_step >= self._followup_eligible_step(state)
            and active_count < self.maximum_total
        ):
            need = self.maximum_total - active_count
            if self.maximum_followup_size is not None:
                need = min(need, self.maximum_followup_size)
            return "topup", need
        if (
            self.recovery_enabled
            and state.dispatches
            and not (self.recovery_guardrails and state.recovery_sent)
        ):
            deadline = max(
                int(row["step"]) + ceil(int(row["eta_steps"]) * self.travel_time_factor)
                + self.arrival_grace_steps
                for row in state.dispatches
            )
            active = any(
                (report.get("task") or {}).get("target_id") == state.target_id
                for report in reports.values()
            )
            if (
                not active
                and int(step) >= deadline
                and state.last_seen_step >= deadline
                and int(step) - state.last_seen_step <= 5
                and len(state.assigned_keys) < self.recovery_maximum_total
            ):
                return "recovery", min(2, self.recovery_maximum_total - len(state.assigned_keys))
        return None, 0

    def assign(
        self,
        step: int,
        reports: Mapping[str, Mapping],
        targets: Mapping[int, Mapping],
        protected_keys: frozenset[str] = frozenset(),
        borrowable_keys: frozenset[str] = frozenset(),
        borrow_limit: int = 0,
    ) -> tuple[StrikeAssignment, ...]:
        if not self.enabled:
            return ()
        self.metrics["calls"] += 1
        self.merge_knowledge(reports)
        self._observe_targets(step, targets)
        self._observe_bindings(step, reports)
        self._observe_progress(step, reports)
        self.metrics["legal_targets"] += len(self.targets)
        created: list[StrikeAssignment] = []
        used: set[str] = set()
        borrowed_count = 0

        eligible = []
        for target_id, state in self.targets.items():
            wave, need = self._wave_need(step, state, reports)
            if not wave or need <= 0:
                continue
            preview = self._candidates(
                step, state, reports, protected_keys, borrowable_keys, set(), wave
            )
            if self.scarcity_priority:
                available = len(preview)
                minimum_slack = min((row[4] for row in preview), default=10**9)
                priority = (
                    available == 0,
                    available if available else 10**9,
                    minimum_slack,
                    state.first_seen_step,
                    target_id,
                )
            else:
                priority = (state.first_seen_step, target_id)
            if self.primary_wave_priority:
                priority = ({"primary": 0, "topup": 1, "recovery": 2}[wave],) + priority
            eligible.append((priority, target_id, state, wave, need))

        # Candidate-scarce targets with the least life/ETA slack get first use
        # of this component's free Ls. Earlier variants retain oldest-first.
        for _, target_id, state, wave, need in sorted(eligible):
            if wave == "topup":
                state.alive_confirmation_step = state.last_seen_step
                if (
                    not self.two_hit_debt_enabled
                    and not self.recovery_enabled
                    and not self.retry_empty_topup
                ):
                    state.topup_sent = True
                self.metrics["alive_confirmations"] += 1
            elif wave == "recovery":
                state.alive_confirmation_step = state.last_seen_step
            candidates = self._candidates(
                step, state, reports, protected_keys, borrowable_keys, used, wave
            )
            if len(candidates) < need:
                self.metrics["insufficient_candidates"] += 1
            created_for_wave = 0
            for borrowed, distance, key, eta, _, _, _ in candidates:
                if created_for_wave >= need:
                    break
                if borrowed and borrowed_count >= max(0, int(borrow_limit)):
                    continue
                if wave == "topup" and (
                    not self.two_hit_debt_enabled
                    and (self.recovery_enabled or self.retry_empty_topup)
                ):
                    state.topup_sent = True
                assignment = StrikeAssignment(
                    unit_key=key,
                    target_id=target_id,
                    target_ref=f"D{target_id}",
                    wave=wave,
                    distance_m=distance,
                    eta_steps=eta,
                    borrowed_search_keeper=borrowed,
                )
                created.append(assignment)
                created_for_wave += 1
                used.add(key)
                borrowed_count += int(borrowed)
                self.metrics["search_keeper_borrows"] += int(borrowed)
                state.assigned_keys.add(key)
                state.progress_by_key[key] = {
                    "dispatch_step": int(step),
                    "initial_distance_m": distance,
                    "best_distance_m": distance,
                    "last_progress_step": int(step),
                    "last_step": int(step),
                    "last_distance_m": distance,
                    "retired_reason": None,
                    "away_start_step": None,
                    "away_start_distance_m": None,
                    "away_samples": 0,
                    "approach_confirmation_checked": False,
                    "approach_confirmation_step": None,
                }
                state.dispatches.append({
                    "step": int(step),
                    "unit_key": key,
                    "wave": wave,
                    "distance_m": distance,
                    "eta_steps": eta,
                    "borrowed_search_keeper": borrowed,
                })
                self.metrics[f"{wave}_assignments"] += 1
                if self.two_hit_debt_enabled and wave in {"topup", "recovery"}:
                    self.metrics["two_hit_debt_assignments"] += 1
            if wave == "recovery" and created_for_wave:
                state.recovery_sent = True
            if (
                self.two_hit_debt_enabled
                and self._followup_count(state) >= self.debt_followup_budget
            ):
                state.topup_sent = True
            self._refresh_expected_two_hit(state)
        return tuple(created)

    def releasable_commitments(
        self,
        reports: Mapping[str, Mapping],
    ) -> tuple[CommitmentRelease, ...]:
        """Return still-bound Ls disproved by the 20-step own-track check.

        Retirement and replacement keep the historical dispatch ledger intact.
        This query only exposes units whose current task is still bound to the
        retired target, so the runtime may return them to their existing search
        route without treating other retirement reasons as reusable capacity.
        """

        rows: list[CommitmentRelease] = []
        for target_id, state in sorted(self.targets.items()):
            for key in sorted(state.ineffective_keys):
                progress = state.progress_by_key.get(key) or {}
                if progress.get("retired_reason") != "no_effective_approach":
                    continue
                report = reports.get(key)
                task = (report or {}).get("task") or {}
                if task.get("target_id") != target_id:
                    continue
                confirmation_step = progress.get("approach_confirmation_step")
                if confirmation_step is None:
                    continue
                rows.append(CommitmentRelease(
                    unit_key=key,
                    target_id=target_id,
                    reason="no_effective_approach",
                    confirmation_step=int(confirmation_step),
                ))
        self.metrics["releasable_commitment_queries"] += 1
        self.metrics["releasable_commitments"] += len(rows)
        return tuple(rows)

    def audit(self) -> dict:
        return {
            "enabled": self.enabled,
            "scope": "one legal runtime communication group",
            "uses_hidden_target_truth": False,
            "uses_target_health": False,
            "primary_size": self.primary_size,
            "maximum_total": self.maximum_total,
            "arrival_grace_steps": self.arrival_grace_steps,
            "travel_time_factor": self.travel_time_factor,
            "remaining_reserve_steps": self.remaining_reserve_steps,
            "recovery_enabled": self.recovery_enabled,
            "recovery_maximum_total": self.recovery_maximum_total,
            "retry_empty_topup": self.retry_empty_topup,
            "turn_aware": self.turn_aware,
            "progress_recovery_enabled": self.progress_recovery_enabled,
            "scarcity_priority": self.scarcity_priority,
            "primary_wave_priority": self.primary_wave_priority,
            "soft_heading": self.soft_heading,
            "recovery_guardrails": self.recovery_guardrails,
            "sustained_away_progress": self.sustained_away_progress,
            "progress_window_steps": self.progress_window_steps,
            "progress_min_delta_m": self.progress_min_delta_m,
            "progress_away_step_delta_m": self.progress_away_step_delta_m,
            "heading_cosine_minimum": self.heading_cosine_minimum,
            "borrowed_heading_cosine_minimum": self.borrowed_heading_cosine_minimum,
            "borrowed_max_distance_m": self.borrowed_max_distance_m,
            "recovery_max_distance_m": self.recovery_max_distance_m,
            "followup_max_distance_m": self.followup_max_distance_m,
            "minimum_active_for_recovery": self.minimum_active_for_recovery,
            "recovery_not_before_two_hit": self.recovery_not_before_two_hit,
            "reported_active_for_recovery": self.reported_active_for_recovery,
            "single_followup_wave": self.single_followup_wave,
            "maximum_followup_size": self.maximum_followup_size,
            "two_hit_debt_enabled": self.two_hit_debt_enabled,
            "debt_required_hits": 2,
            "debt_followup_budget": self.debt_followup_budget,
            "dynamic_followup_feasibility": self.dynamic_followup_feasibility,
            "debt_commitment_replacement": self.debt_commitment_replacement,
            "deferred_primary_keys": sorted(self.deferred_primary_keys),
            "post_thrust_classifier": {
                "enabled": self.post_thrust_classifier,
                "normal_dispatch_before_step": 600,
                "powered_completion_deadline_step": 700,
                "coast_envelopes_m": {"700_849": 10000, "850_949": 5000, "950_plus": 3000},
                "coast_requires_nonnegative_heading_cosine": True,
            },
            "post_thrust_soft_classifier": {
                "enabled": self.post_thrust_soft_classifier,
                "preserves_prior_dispatch": True,
                "rejects_lifetime_feasible_candidates": False,
                "powered_preference": "finish major turn before step 700",
                "coast_preference": "aligned candidate inside 10/5/3 km envelope",
            },
            "effective_commitment_classifier": {
                "enabled": self.effective_commitment_classifier,
                "mode": "soft_v2c" if self.effective_commitment_classifier else "off",
                "rejects_lifetime_feasible_candidates": False,
                "powered_preference": "heading-aligned nominal completion before step 700",
                "coast_preference": "heading-first soft ordering; no hard rejection",
            },
            "approach_confirmation": {
                "enabled": self.approach_confirmation_enabled,
                "window_steps": self.approach_confirmation_window_steps,
                "minimum_progress_m": self.approach_confirmation_min_progress_m,
                "replacement_deadline_step": 700,
                "uses_own_track_only": True,
            },
            "post_thrust_followup_gate": {
                "enabled": self.post_thrust_followup_gate,
                "scope": "topup and recovery waves only",
                "heading_cosine_minimum": self.post_thrust_followup_heading_minimum,
                "distance_envelopes_m": {
                    "700_849": 10000,
                    "850_949": 5000,
                    "950_plus": 3000,
                },
                "primary_wave_remains_soft": True,
            },
            "metrics": dict(self.metrics),
            "targets": {
                str(target_id): {
                    "first_seen_step": state.first_seen_step,
                    "last_seen_step": state.last_seen_step,
                    "assigned_keys": sorted(state.assigned_keys),
                    "active_assigned_keys": sorted(self._active_assigned_keys(state)),
                    "ineffective_keys": sorted(state.ineffective_keys),
                    "progress_by_key": {
                        key: dict(value)
                        for key, value in sorted(state.progress_by_key.items())
                    },
                    "expected_two_hit_step": state.expected_two_hit_step,
                    "topup_eligible_step": (
                        None if state.expected_two_hit_step is None
                        else self._followup_eligible_step(state)
                    ),
                    "alive_confirmation_step": state.alive_confirmation_step,
                    "recovery_sent": state.recovery_sent,
                    "topup_sent": state.topup_sent,
                    "followup_assigned_count": self._followup_count(state),
                    "followup_budget_remaining": max(
                        0, self.debt_followup_budget - self._followup_count(state)
                    ) if self.two_hit_debt_enabled else None,
                    "dispatches": list(state.dispatches),
                }
                for target_id, state in sorted(self.targets.items())
            },
        }
