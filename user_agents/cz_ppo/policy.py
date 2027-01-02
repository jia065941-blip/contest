"""Frozen CZ upper policy plus V12-R3 PPO on the final public interface.

This module keeps the selected A00--A11 candidate, strategic tree, HP tree,
prior and checkpoint.  Optional ultra overlays may recompile public-opening
deployment geometry and arrival timing without reading hidden targets.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np

from user_agents.base import BaseAgent, BaseDeployment
from .compat import CoordinateAdapter, SharedSnapshot, field
from .frontier_plan import apply_frontier_plan, l_frontier_budget
from .ultra_flight import UltraFlight, l_budget, vector
from .l_search.integration import install_search_route_override
from .l_search.lane_guard import LaneGuardDecision, LaneSearchGuard
from .l_search.lifecycle import LSearchLifecycle
from .l_search.gap_repair import ComponentGapRepair
from .l_search.rolling_coverage import RollingCoverageRepair
from .j1_search_progress import resume as resume_search_progress
from .l_search.shadow_trace import LSearchShadowRecorder
from .l_search.strike_conversion import LStrikeConversionSkill
from .l_search.frontier_compression import apply_l_frontier_compression


FINAL_ROOT = Path(__file__).resolve().parents[2]
RELEASE = Path(os.environ.get(
    "CZ_RELEASE",
    str(FINAL_ROOT / "vendor/cz_release"),
)).resolve()
APP = RELEASE / "app"
for source in (APP, APP / "deps", APP / "deps/engine", APP / "r3"):
    if str(source) not in sys.path:
        sys.path.append(str(source))

from design.planner_v2 import compile_plan, step_group as frozen_step_group  # noqa: E402

# Load the exact released red task package under a private package name.  The
# final environment owns ``user_agents`` already, so replacing that namespace
# would accidentally swap parts of the official interface.
_LEGACY_RED = APP / ".runtime/environment/user_agents/red"
_legacy_spec = importlib.util.spec_from_file_location(
    "cz_final_legacy_red",
    _LEGACY_RED / "__init__.py",
    submodule_search_locations=[str(_LEGACY_RED)],
)
_legacy_package = importlib.util.module_from_spec(_legacy_spec)
sys.modules.setdefault("cz_final_legacy_red", _legacy_package)
_legacy_spec.loader.exec_module(_legacy_package)
from cz_final_legacy_red.commander import RedBaselineCommander  # noqa: E402
from cz_final_legacy_red.contracts import Position  # noqa: E402
from cz_final_legacy_red.priors import initial_targets_from_observation  # noqa: E402
from r3_runtime.local_runtime import LocalAvoidRuntimePolicy  # noqa: E402
from harness.cooperative_system import runtime as cooperative_runtime  # noqa: E402
from harness.skill_discovery.common import digest as state_digest  # noqa: E402
from skills import cooperation as strategic_compiler  # noqa: E402
from skills import feature_projector, merged_policy, proposal  # noqa: E402
from skills.alternatives import alternatives  # noqa: E402


KIND = {21000: "H", 21001: "M", 21002: "L"}
OWN_INITIAL_CLOCK_S = 1783391450.0
_STATE = None


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _load(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


HP = _load("cz_final_frozen_hp_tree", APP / "skills/hp_tree/runtime.py")
PRIOR = _load("cz_final_frozen_prior", APP / "prior_t03_make/policy.py")
PRIOR_PARAMETERS = _read(APP / "prior_t03_make/parameters.json")
CHOICES = _read(RELEASE / "opening/frozen_choices.json")["choices"]


class StrategicOverlay:
    """The released merged strategic selector, with no evaluator instrumentation."""

    MASK = {"KEEP": 0, "A": 1, "B": 2, "AB": 3}

    def __init__(self):
        anchor, provenance = strategic_compiler.load_anchor()
        self.binder = strategic_compiler.EventBinder(anchor)
        self.provenance = provenance
        self.strategy = None
        self.stats = Counter()

    def step(self, plan, current, targets, time_s, memory):
        response = frozen_step_group(plan, current, targets, time_s, memory)
        if self.binder.event is not None or time_s > 900 or time_s % 15:
            return response
        context = strategic_compiler.project_context(
            strategic_compiler._legacy().context(
                plan, current, targets, time_s, OWN_INITIAL_CLOCK_S, response
            )
        )
        before = len(self.binder.attempts)
        try:
            event = self.binder.consider(context, response)
        except (ValueError, KeyError, TypeError) as error:
            self.stats["proposal_rejected:" + str(error)[:150]] += 1
            return response
        if len(self.binder.attempts) != before:
            self.stats["proposal_calls"] += 1
        if event is None:
            return response
        roles = copy.deepcopy(event["roles"])
        features = feature_projector.features(context, roles)
        candidates = alternatives(context, roles)
        public = [
            {"candidate_id": "C" + str(index + 1), "features": candidate["features"]}
            for index, candidate in enumerate(candidates)
        ]
        binding_decision = proposal.choose(features, public)
        tree_binding = {
            "status": "no_alternate_at_first_old_opportunity",
            "roles": None,
            "features": None,
            "prediction": None,
        }
        choices = {"merged": "KEEP"}
        if binding_decision["candidate_id"] is not None:
            index = next(
                index for index, item in enumerate(public)
                if item["candidate_id"] == binding_decision["candidate_id"]
            )
            alternate = candidates[index]
            alternate_roles = alternate["roles"]
            assert alternate_roles[0] == roles[0]
            assert alternate_roles[1]["unit"] != roles[1]["unit"]
            strategic_compiler.validate_roles(alternate_roles, context)
            for mask in (0, 1):
                assert json.dumps(strategic_compiler.merge(response, roles, mask, context)) == json.dumps(
                    strategic_compiler.merge(response, alternate_roles, mask, context)
                )
            prediction = merged_policy.predict(alternate["features"])
            choices["merged"] = prediction["choice"]
            assert choices["merged"] in ("KEEP", "A")
            tree_binding = {
                "status": "valid_alternate",
                "roles": copy.deepcopy(alternate_roles),
                "features": alternate["features"],
                "prediction": prediction,
            }
        choice = choices["merged"]
        mask = self.MASK[choice]
        self.strategy = {
            "time_s": time_s,
            "original_roles": roles,
            "legal_features": features,
            "tree_binding": tree_binding,
            "binding_decision": binding_decision,
            "choices": choices,
            "anchor_provenance": self.provenance,
            "event": copy.deepcopy(event),
            "actors_removed": 0,
            "applied_choice": choice,
            "applied_mask": mask,
            "quality": strategic_compiler.coverage_audit(response, roles, mask, context),
        }
        self.stats["strategic_events"] += 1
        return strategic_compiler.merge(response, roles, mask, context)


class Motion:
    """Unchanged V12-R3 checkpoint and mission_v12 gate."""

    def __init__(self, max_steps):
        import torch

        os.environ["LOCAL_AVOID_GATE_MODE"] = "mission_v12"
        torch.set_num_threads(1)
        self.policy = LocalAvoidRuntimePolicy(max_steps=max_steps)
        self.policy.load(str(APP / "r3/model.pt"))
        assert self.policy.model.algorithm_name == "local_avoid_set_attention_ppo_v1"
        assert self.policy.model.config.actor_obs_dim == 85
        assert self.policy.gate_mode == "mission_v12"
        self.skip_forced_inference = (
            os.environ.get("CZ_SKIP_FORCED_INFERENCE") == "1" and not self.policy._rollout_mode
        )
        self.actor_only_inference = (
            os.environ.get("CZ_ACTOR_ONLY_INFERENCE") == "1" and not self.policy._rollout_mode
        )
        self.calls = Counter()
        self.nonzero = Counter()
        self.audit = Counter()

    def action(self, agent, goal):
        observation = agent.legacy_observation
        encoded = self.policy.encode_motion_observation(
            observation,
            agent_id=agent.agent_index,
            entity_id=agent.entity_id,
            launch_step=agent.launch_step,
            maneuver_state=agent.set_acc_z_z,
            goal_position=SimpleNamespace(lon=goal[0], lat=goal[1]),
        )
        assert encoded.shape == (85,)
        mask = self.policy.prepare_action_mask(encoded, np.ones(3, dtype=np.bool_))
        selected = self.select_motion_action(encoded, mask)
        acceleration = (-1.0, 0.0, 1.0)[selected]
        agent.set_acc_z_z = int(acceleration)
        kind = KIND[observation["self"]["type"]]
        self.calls[kind] += 1
        self.nonzero[kind] += int(acceleration != 0)
        self.audit["encoded_85"] += 1
        self.audit["mask_unrestricted" if mask.all() else "mask_restricted"] += 1
        return [0, agent.entity_id, acceleration, 0]

    def select_motion_action(self, encoded, mask):
        # The frozen non-recurrent inference has no state updates. With
        # exactly one allowed action the deterministic masked argmax is fixed.
        if self.skip_forced_inference:
            allowed = np.flatnonzero(mask)
            if len(allowed) == 1:
                return int(allowed[0])
        if self.actor_only_inference:
            import torch

            model = self.policy.model
            actor = model._normalize_actor(np.asarray(encoded, dtype=np.float32), False)
            actor = torch.as_tensor(actor, dtype=torch.float32, device=model.device)
            with torch.no_grad():
                logits = model.network.actor_logits(actor)
                permitted = torch.as_tensor(mask, dtype=torch.bool, device=model.device)
                logits = logits.masked_fill(~permitted, torch.finfo(logits.dtype).min)
                if bool(torch.isfinite(logits).all()):
                    selected = int(torch.argmax(logits).item())
                    if mask[selected]:
                        return selected
        return self.policy.select_action(encoded, mask)


class Group:
    def __init__(self, state, members):
        self.state = state
        self.members = frozenset(members)
        self.reports = {}
        self.prepared = -1
        self.key = state_digest(sorted(members))[:12]
        self.baseline = RedBaselineCommander(
            state.public_targets,
            "r8_satellite_packages",
            seed=state.seed,
            search_polygon=state.polygon,
        )
        for entity_id in self.members:
            self.baseline.register_platform(entity_id)
        self.plan_memory = {}
        self.prior_memory = {}
        self.prior_started = {}
        self.wave = 0
        self.satellite_requests = set()
        self.targets = {}
        self.actions = {}
        self.l_search_discovery_logged = set()
        joint_v3 = os.environ.get("CZ_L_SEARCH_V5_JOINT_V3", "0") == "1"
        joint_v4 = state.l_search_v5_joint_v4_enabled
        joint_v41 = state.l_search_v5_joint_v41_enabled
        joint_v42 = state.l_search_v5_joint_v42_enabled
        joint_v43 = state.l_search_v5_joint_v43_enabled
        joint_v431 = state.l_search_v5_joint_v431_enabled
        post_thrust_classifier = state.l_post_thrust_classifier_enabled
        post_thrust_soft_classifier = state.l_post_thrust_soft_classifier_enabled
        effective_commitment_classifier = (
            state.l_strike_effective_commitment_v2c_enabled
        )
        effective_commitment_v2d = (
            state.l_strike_effective_commitment_v2d_enabled
        )
        debt_profile = joint_v43 or joint_v431
        dense_h_profile = (
            joint_v4 or joint_v41 or joint_v42 or joint_v43 or joint_v431
        ) and state.map_tier == "H"
        fast_em_recovery = joint_v4 and state.map_tier in ("E", "M")
        conservative_em_followup = (joint_v41 or joint_v42) and state.map_tier in ("E", "M")
        conservative_h_followup = joint_v42 and state.map_tier == "H"
        self.l_strike_conversion = LStrikeConversionSkill(
            enabled=os.environ.get("CZ_L_STRIKE_V3", "0") == "1",
            recovery_enabled=os.environ.get("CZ_L_STRIKE_V4B_RECOVERY", "0") == "1",
            retry_empty_topup=(
                os.environ.get("CZ_L_SEARCH_V5_JOINT", "0") == "1"
                or os.environ.get("CZ_L_SEARCH_V5_TOPUP_RETRY", "0") == "1"
                or os.environ.get("CZ_L_SEARCH_V5_JOINT_V2", "0") == "1"
                or joint_v3
                or joint_v4
                or joint_v41
                or joint_v42
                or joint_v43
                or joint_v431
            ),
            turn_aware=(
                os.environ.get("CZ_L_SEARCH_V5_JOINT_V2", "0") == "1"
                or joint_v3
                or joint_v4
                or joint_v41
                or joint_v42
                or joint_v43
                or joint_v431
            ),
            progress_recovery_enabled=(
                os.environ.get("CZ_L_SEARCH_V5_JOINT_V2", "0") == "1"
                or joint_v3
                or joint_v4
                or joint_v41
                or joint_v42
                or joint_v43
                or joint_v431
            ),
            scarcity_priority=(
                os.environ.get("CZ_L_SEARCH_V5_JOINT_V2", "0") == "1"
                or joint_v3
                or joint_v4
                or joint_v41
                or joint_v42
                or joint_v43
                or joint_v431
            ),
            primary_wave_priority=joint_v3 or joint_v4 or joint_v41 or joint_v42 or debt_profile,
            soft_heading=joint_v3 or joint_v4 or joint_v41 or joint_v42 or debt_profile,
            recovery_guardrails=joint_v3 or joint_v4 or joint_v41 or joint_v42 or debt_profile,
            sustained_away_progress=joint_v3 or joint_v41 or joint_v42 or debt_profile or dense_h_profile,
            progress_window_steps=(
                30 if fast_em_recovery else 120 if joint_v3 or dense_h_profile else 60
            ),
            recovery_max_distance_m=10_000.0,
            followup_max_distance_m=(
                10_000.0 if conservative_em_followup or conservative_h_followup else None
            ),
            minimum_active_for_recovery=(
                2 if conservative_em_followup or conservative_h_followup else None
            ),
            recovery_not_before_two_hit=(
                conservative_em_followup or conservative_h_followup
            ),
            reported_active_for_recovery=conservative_h_followup,
            single_followup_wave=conservative_h_followup,
            maximum_followup_size=2 if conservative_h_followup else None,
            two_hit_debt_enabled=debt_profile,
            debt_followup_budget=2,
            dynamic_followup_feasibility=debt_profile,
            debt_commitment_replacement=joint_v431,
            deferred_primary_keys=(
                state.l_search_attack_ready_keys
                if (
                    conservative_h_followup
                    or joint_v43
                    or (joint_v431 and state.map_tier == "H")
                )
                else frozenset()
            ),
            post_thrust_classifier=post_thrust_classifier,
            post_thrust_soft_classifier=post_thrust_soft_classifier,
            effective_commitment_classifier=effective_commitment_classifier,
            approach_confirmation_enabled=effective_commitment_v2d,
            approach_confirmation_window_steps=20,
            approach_confirmation_min_progress_m=250.0,
            post_thrust_followup_gate=effective_commitment_v2d,
            post_thrust_followup_heading_minimum=0.25,
            travel_time_factor=(
                1.3 if os.environ.get("CZ_L_STRIKE_V4_PRECISION", "0") == "1" else 1.0
            ),
            remaining_reserve_steps=(
                120 if os.environ.get("CZ_L_STRIKE_V4_PRECISION", "0") == "1" else 0
            ),
            distance_fn=cooperative_runtime.distance,
        )

        if state.compiled.get("j15_late"):
            sat = state.plan["satellite"]
            self.l_strike_conversion.j15_end = sat["planned_trigger_s"] + sat["duration_s"]
        if state.compiled.get("j21_window"):
            from . import j21_window
            j21_window.configure(self, state)
        if state.compiled.get("j23_near"):
            from . import j23_near
            j23_near.response(self, state)
        if state.compiled.get("j24_transfer"):
            from . import j24_transfer
            j24_transfer.response(self, state)
        if state.compiled.get("j28_scout"):
            from . import j28_scout
            j28_scout.response(self, state)
        if state.compiled.get("j29_coast"):
            from . import j29_coast
            j29_coast.response(self, state)
        if state.compiled.get("j30_cross"):
            from . import j30_cross
            j30_cross.response(self, state)
        if state.compiled.get("j31_horizon"):
            from . import j31_horizon
            j31_horizon.response(self, state)
        if state.compiled.get("j35_wind"):
            from . import j35_wind
            j35_wind.response(self, state)
        if state.compiled.get("j36_span"):
            from . import j36_span
            j36_span.response(self, state)
        if state.compiled.get("j38_wave0"):
            from . import j38_wave0
            j38_wave0.response(self, state)
        if state.compiled.get("j41_wave0"):
            from . import j41_wave0
            j41_wave0.response(self, state)

    def receive(self, observation, task):
        entity_id = int(observation["entity_id"])
        if entity_id not in self.members:
            raise ValueError("Cross-group report")
        self.reports[entity_id] = (copy.deepcopy(observation), copy.deepcopy(task))

    def prepare(self, step):
        if self.prepared == step:
            return self
        self.prepared = step
        current = {
            entity_id: (observation, task)
            for entity_id, (observation, task) in self.reports.items()
            if observation["step"] == step
        }
        assert set(current) <= self.members
        self.baseline.begin_step(tuple(observation for observation, _ in current.values()))
        self.targets = {target.entity_id: target for target in self.baseline.targets}
        state = self.state
        refs = {
            target_id: state.initial_ref_by_id.get(target_id, "D" + str(target_id))
            for target_id in self.targets
        }
        ids = {reference: target_id for target_id, reference in refs.items()}
        legal_targets = {
            refs[target_id]: {
                "type": target.entity_type,
                "position": [target.position.lon, target.position.lat, target.position.alt],
                "timestamp_s": self.baseline.track_fusion._observed_at.get(target_id, 0) / 1000.0,
            }
            for target_id, target in self.targets.items()
        }
        reports = {}
        for entity_id, (observation, task) in current.items():
            own = observation["self"]
            position = own["position"]
            key = state.key_by_id[entity_id]
            life = max(0, (1800 if own["type"] == 21002 else state.max_steps) - step)
            flight = observation.get("ultra_flight_budget")
            if flight is not None:
                life = flight["scheduling_budget_s"]
            reports[key] = {
                "position": [position["lon"], position["lat"], position["alt"]],
                "task": copy.deepcopy(task),
                "remaining_life_s": life,
                "stage": own.get("stage", 0),
                "visible": own.get("isVisible", True),
                "health": own.get("health", 0),
                "satellite_active": bool(observation.get("is_using_satellite", False)),
            }
            if flight is not None:
                reports[key]["ultra_flight_budget"] = flight
                reports[key]["public_position_m"] = observation["ultra_public_position_m"]
            peer = (own.get("commRangeInfo") or {}).get(entity_id, {})
            velocity = own.get("vel_ecf") or peer.get("velEcf")
            if velocity is not None:
                reports[key]["velocity"] = [velocity[axis] for axis in ("x", "y", "z")]
        boundary_ready = state.l_search_boundary_lifecycle.observe(step, reports)
        if state.l_search_v5_enabled or state.l_search_lifecycle_enabled:
            state.l_search_gap_repair.observe(step, reports)
            active_leases = state.l_search_gap_repair.protected_keys(reports)
            for entity_id, (_, task) in current.items():
                key = state.key_by_id[entity_id]
                if task.get('l_search_gap_repair') and key not in active_leases:
                    if task.get('target_id') is None and task.get('l_search_original_waypoints'):
                        task['waypoints'] = copy.deepcopy(task['l_search_original_waypoints'])
                        task['waypoint_index'] = task.get('l_search_original_index', 0)
                    task.pop('l_search_original_waypoints', None)
                    task.pop('l_search_original_index', None)
                    task['l_search_gap_repair'] = False
                    reports[key]['task'] = copy.deepcopy(task)
        response = state.strategic.step(state.plan, reports, legal_targets, step, self.plan_memory)
        response, lane_guard = state.l_search_lane_guard.filter_orders(response, reports)
        if boundary_ready:
            # Boundary completion releases only the units that actually reached
            # the public forward edge.  It must not protect or release an
            # entire lane, and therefore restores the frozen E/M eligibility.
            lane_guard = LaneGuardDecision(
                protected_keys=lane_guard.protected_keys - boundary_ready,
                active_lanes=lane_guard.active_lanes,
                searcher_count=lane_guard.searcher_count,
                borrowable_keys=lane_guard.borrowable_keys - boundary_ready,
            )
        state.l_search_gap_repair.observe(step, reports)
        gap_protected = state.l_search_gap_repair.protected_keys(reports)
        if gap_protected:
            lane_guard = LaneGuardDecision(
                protected_keys=lane_guard.protected_keys | gap_protected,
                active_lanes=lane_guard.active_lanes,
                searcher_count=lane_guard.searcher_count,
                borrowable_keys=lane_guard.borrowable_keys - gap_protected,
            )
        if state.l_search_lifecycle_enabled:
            for entity_id, (_, task) in current.items():
                key = state.key_by_id[entity_id]
                if not key.startswith("L"):
                    continue
                previous_phase = task.get("l_search_lifecycle_phase")
                if task.get("target_id") is not None:
                    phase = "attack"
                elif task.get("l_search_gap_repair"):
                    phase = "repair"
                elif (
                    key in boundary_ready
                    or key in state.l_search_lane_guard.finished_routes
                ):
                    phase = "strike_ready"
                else:
                    phase = "primary_search"
                task["l_search_lifecycle_phase"] = phase
                reports[key]["task"] = copy.deepcopy(task)
                if previous_phase != phase:
                    state.metrics[f"l_lifecycle_transition_{phase}"] += 1
        self.plan_memory = response["memory"]
        self.satellite_requests = {
            state.id_by_key[key]
            for key in response.get("request_satellite", [])
            if key in reports
        }
        if state.compiled.get("j23_sky"):
            from . import j23_sky
            j23_sky.request(self, step)
        if state.compiled.get("j23_near"):
            from . import j23_near
            j23_near.request(self, step)
        if state.compiled.get("j24_transfer"):
            from . import j24_transfer
            j24_transfer.request(self, step)
        proposals = {}
        self.actions = {}
        for key, order in response.get("orders", {}).items():
            if key not in reports:
                raise ValueError("Cross-group plan command")
            if state.l_search_v5_enabled and key in gap_protected and order['kind']=='search':
                resume_search_progress(state.l_search_gap_repair.assignments.get(key),
                                       current[state.id_by_key[key]][1], order)
                continue
            # A bounded gap scan is a one-shot commitment.  Do not let a
            # transient strategic nomination overwrite it before completion
            # or its 150-step deadline; attack capacity was reserved before
            # the assignment was admitted.
            if key in gap_protected and order["kind"] == "attack":
                state.metrics["l_search_gap_repair_order_blocks"] += 1
                continue
            entity_id = state.id_by_key[key]
            task = current[entity_id][1]
            if order["kind"] == "attack":
                reference = order["target_ref"]
                if reference not in ids:
                    raise ValueError("Plan attempted unknown target")
                target_id = ids[reference]
                target_type = self.targets[target_id].entity_type
                role = KIND[current[entity_id][0]["self"]["type"]]
                if (role == "L") != (target_type == 9500):
                    raise ValueError("Illegal target type")
                if role == "L" and task.get("target_id") != target_id:
                    if task.get("target_id") is not None:
                        raise ValueError("Prior-bound L cannot abandon its target")
                    if state.l_post_thrust_classifier_enabled and step >= 600:
                        # After step 600, target-specific phase feasibility is
                        # handled by LStrikeConversionSkill.  The frozen prior
                        # has only a lifetime scalar and cannot enforce the
                        # powered deadline or coast heading envelope.
                        state.metrics["l_phase_prior_proposals_deferred"] += 1
                        continue
                    proposals.setdefault(target_id, []).append(entity_id)
                    continue
                if task.get("target_id") not in (None, target_id):
                    state.metrics["hm_reassignments"] += 1
                task.update(copy.deepcopy(order))
                target = self.targets[target_id]
                task.update(target_id=target_id, last_point=[target.position.lon, target.position.lat])
            elif order["kind"] == "search":
                if task.get("target_id") is not None:
                    raise ValueError("Cannot silently discard committed attack task")
                task.update(copy.deepcopy(order))
                task["target_id"] = None
            else:
                raise ValueError("Unsupported Astra task")
        if state.l_strike_effective_commitment_v2c_enabled:
            # V2C preserves the legal dark-target track exposed to the frozen
            # upper policy, but lets the L strike skill choose the actual
            # three commitments using own position, velocity and remaining
            # life.  The upper policy's unit nominations are audit-only here.
            # This prevents a distance-only prior nomination from permanently
            # consuming the primary wave with post-thrust, wrong-way units.
            state.metrics["l_effective_commitment_prior_proposals_deferred"] += sum(
                len(rows) for rows in proposals.values()
            )
        elif state.l_post_thrust_classifier_enabled and step >= 600:
            state.metrics["l_phase_prior_calls_skipped"] += 1
        else:
            self._dispatch_prior(step, current, proposals, lane_guard)
        strike_targets = {
            target_id: {
                "type": target.entity_type,
                "position": [target.position.lon, target.position.lat, target.position.alt],
                "observed_step": int(self.baseline.track_fusion._observed_at.get(target_id, 0) / 1000),
            }
            for target_id, target in self.targets.items()
            if target.entity_type == 9500
        }
        strike_reports = {
            state.key_by_id[entity_id]: {
                "position": reports[state.key_by_id[entity_id]]["position"],
                "task": task,
                "remaining_life_s": reports[state.key_by_id[entity_id]]["remaining_life_s"],
                "velocity": reports[state.key_by_id[entity_id]].get("velocity"),
            }
            for entity_id, (_, task) in current.items()
        }
        if state.l_search_v5_enabled or state.l_phase_v2e_enabled:
            for target_id, target in strike_targets.items():
                if target_id in self.l_search_discovery_logged:
                    continue
                self.l_search_discovery_logged.add(target_id)
                candidates = []
                for key, report in strike_reports.items():
                    if not key.startswith('L'):
                        continue
                    task = report['task']
                    if task.get('target_id') not in (None,target_id):
                        continue
                    distance = cooperative_runtime.distance(report['position'][:2],target['position'][:2])
                    eta = distance / 100.0
                    if eta + 120 < report['remaining_life_s']:
                        borrowable = (
                            state.l_search_v5_joint_enabled
                            and key in lane_guard.borrowable_keys
                        )
                        candidates.append(dict(unit_key=key,distance_m=distance,nominal_eta_s=eta,
                            protected=key in lane_guard.protected_keys,
                            borrowable=borrowable))
                state.l_search_discovery_capacity.append(dict(step=step,group=self.key,
                    target_id=target_id,observed_step=target['observed_step'],
                    nominally_reachable_L=candidates,
                    available_count=sum(
                        not c['protected'] or c['borrowable'] for c in candidates
                    )))
        keeper_borrow_limit = min(3, len(lane_guard.borrowable_keys))
        for assignment in self.l_strike_conversion.assign(
            step,
            strike_reports,
            strike_targets,
            lane_guard.protected_keys,
            lane_guard.borrowable_keys if state.l_search_v5_joint_enabled else frozenset(),
            keeper_borrow_limit if state.l_search_v5_joint_enabled else 0,
        ):
            entity_id = state.id_by_key[assignment.unit_key]
            task = current[entity_id][1]
            target = self.targets[assignment.target_id]
            if (
                state.l_strike_effective_commitment_v2d_enabled
                and task.get("kind") == "search"
                and task.get("target_id") is None
            ):
                state.l_search_gap_repair.note_search_extraction(
                    step,
                    assignment.unit_key,
                    strike_reports[assignment.unit_key]["position"],
                    task.get("waypoints") or [],
                    int(task.get("waypoint_index", 0)),
                )
            task.update(
                kind="attack",
                target_id=assignment.target_id,
                target_ref=assignment.target_ref,
                binding="l_strike_conversion",
                last_point=[target.position.lon, target.position.lat],
                handoff_step=step,
                handoff_event=f"{assignment.target_ref}:{assignment.wave}",
                l_search_keeper_borrowed=assignment.borrowed_search_keeper,
                l_search_keeper_borrowed_step=(
                    step if assignment.borrowed_search_keeper else None
                ),
                l_search_lifecycle_phase=(
                    "attack_debt" if state.l_search_lifecycle_enabled
                    and assignment.wave in {"topup", "recovery"}
                    else "attack_primary"
                ),
            )
            state.metrics[f"l_strike_v3_{assignment.wave}_assignments"] += 1
            state.l_strike_events.append({
                "step": step,
                "group": self.key,
                "event": "l_strike_assignment",
                "wave": assignment.wave,
                "target_id": assignment.target_id,
                "unit_key": assignment.unit_key,
                "entity_id": entity_id,
                "distance_m": assignment.distance_m,
                "eta_steps": assignment.eta_steps,
                "borrowed_search_keeper": assignment.borrowed_search_keeper,
            })
        if state.l_phase_v2f_enabled:
            for release in self.l_strike_conversion.releasable_commitments(
                strike_reports
            ):
                entity_id = state.id_by_key[release.unit_key]
                task = current[entity_id][1]
                if task.get("target_id") != release.target_id:
                    continue
                task.update(
                    kind="search",
                    target_id=None,
                    target_ref=None,
                    binding="v2f_released_commitment",
                    l_strike_released_target_id=release.target_id,
                    l_strike_released_step=step,
                    l_strike_release_reason=release.reason,
                    l_search_lifecycle_phase="strike_ready",
                )
                state.metrics["l_phase_v2f_commitment_releases"] += 1
                state.l_phase_v2f_release_events.append({
                    "step": step,
                    "group": self.key,
                    "event": "l_strike_commitment_release",
                    "target_id": release.target_id,
                    "unit_key": release.unit_key,
                    "entity_id": entity_id,
                    "reason": release.reason,
                    "confirmation_step": release.confirmation_step,
                })
                state.l_strike_events.append(
                    copy.deepcopy(state.l_phase_v2f_release_events[-1])
                )
        strike_knowledge = self.l_strike_conversion.export_knowledge()
        if state.compact_observations:
            strike_knowledge = SharedSnapshot(copy.deepcopy(strike_knowledge))
        for _, task in current.values():
            task["l_strike_knowledge"] = copy.deepcopy(strike_knowledge)
        if not state.compact_observations:
            state.l_strike_audit_by_group[self.key] = self.l_strike_conversion.audit()
        post_reports = {
            state.key_by_id[entity_id]: {
                "position": reports[state.key_by_id[entity_id]]["position"],
                "task": task,
                "remaining_life_s": reports[state.key_by_id[entity_id]]["remaining_life_s"],
            }
            for entity_id, (_, task) in current.items()
        }
        # Every currently legal hidden nest keeps a three-L attack budget.
        # Gap repair may only use truly redundant searchers after that reserve.
        dark_target_ids = {
            target_id for target_id, target in self.targets.items()
            if target.entity_type == 9500
        }
        assigned_per_target = Counter(
            task.get("target_id")
            for entity_id, (_, task) in current.items()
            if current[entity_id][0]["self"]["type"] == 21002
            and task.get("target_id") in dark_target_ids
        )
        required_dark_commitments = 2 if state.l_search_coverage_v2b_enabled else 3
        attack_reserve = sum(
            max(0, required_dark_commitments - assigned_per_target.get(target_id, 0))
            for target_id in dark_target_ids
        )
        free_searchers = sum(
            1 for key, report in post_reports.items()
            if key.startswith("L")
            and (report.get("task") or {}).get("kind") == "search"
            and (report.get("task") or {}).get("target_id") is None
            and (
                key not in lane_guard.protected_keys
                or (
                    state.l_search_coverage_v2b_enabled
                    and key in lane_guard.borrowable_keys
                )
            )
        )
        component_free_reserve = 3 if state.l_phase_v2e_enabled else 0
        repair_budget = max(
            0, free_searchers - attack_reserve - component_free_reserve
        )
        state.metrics["l_search_gap_repair_attack_reserve"] += attack_reserve
        state.metrics["l_search_gap_repair_component_free_reserve"] += (
            component_free_reserve
        )
        state.metrics["l_search_gap_repair_component_free_reserve_blocks"] += int(
            component_free_reserve > 0
            and free_searchers - attack_reserve <= component_free_reserve
        )
        state.metrics["l_search_gap_repair_budget"] += repair_budget
        repair_protected_keys = (
            lane_guard.protected_keys
            | (boundary_ready if state.ultra_flight.enabled else frozenset())
        )
        if state.l_search_coverage_v2b_enabled:
            # Borrow only lane-guard roles explicitly marked redundant; the
            # last keeper of a represented search lane remains protected.
            repair_protected_keys -= lane_guard.borrowable_keys
        for assignment in state.l_search_gap_repair.assign(
            step, post_reports,
            repair_protected_keys,
            repair_budget
        ):
            entity_id = state.id_by_key[assignment.unit_key]
            task = current[entity_id][1]
            if task.get("target_id") is not None or task.get("kind") != "search":
                continue
            task.setdefault("l_search_original_waypoints", copy.deepcopy(task.get("waypoints", [])))
            if state.l_search_v5_enabled:
                task.setdefault('l_search_original_index', task.get('waypoint_index',0))
            task.update(
                waypoints=[list(point) for point in assignment.old_waypoints],
                waypoint_index=0,
                l_search_gap_repair=True,
                l_search_gap_entry_cell=list(assignment.entry_cell),
                l_search_gap_exit_cell=list(assignment.exit_cell),
                l_search_gap_deadline_step=assignment.deadline_step,
                l_search_lifecycle_phase="repair",
            )
            state.metrics["l_search_gap_repair_assignments"] += 1
        for entity_id, (observation, task) in current.items():
            target_id = task.get("target_id")
            if target_id is not None and target_id in self.targets:
                target = self.targets[target_id]
                task["last_point"] = [target.position.lon, target.position.lat]
                task["kind"] = "attack"
                task["target_ref"] = refs[target_id]
                self.actions[entity_id] = [4, entity_id, target_id, 0]
                state.metrics["attack_coordinate_updates"] += 1
            elif target_id is not None:
                self.actions[entity_id] = None
            else:
                points = task.get("waypoints") or state.units[state.key_by_id[entity_id]]["task"].get("waypoints", [])
                if not points:
                    raise ValueError("Searching unit without executable route")
                index = min(int(task.get("waypoint_index", 0)), len(points) - 1)
                task.update(last_point=list(points[index]), waypoint_index=index)
                self.actions[entity_id] = [2, entity_id, *points[index]]
            self.reports[entity_id] = (observation, task)
        state.metrics["group_preparations"] += 1
        state.metrics["runtime_plan_calls"] += 1
        return self

    def _dispatch_prior(self, step, current, proposals, lane_guard):
        state = self.state
        lroles = {
            state.key_by_id[entity_id]: (entity_id, observation, task)
            for entity_id, (observation, task) in current.items()
            if observation["self"]["type"] == 21002
        }
        if not lroles:
            return
        feedback = {}
        for event, memory in self.prior_memory.items():
            target_id = int(event.split(":")[0][1:])
            start = self.prior_started[event]
            receivers = memory["receiver_roles"]
            feedback[event] = {
                "all_acknowledged": bool(receivers) and all(
                    key in lroles
                    and state.receipts.get(lroles[key][0], {}).get("ack_target") == target_id
                    and state.receipts.get(lroles[key][0], {}).get("ack_step", -1) >= start
                    for key in receivers
                ),
                "any_unavailable": any(key not in lroles for key in receivers),
                "all_exited": bool(receivers) and all(
                    key not in lroles or lroles[key][2].get("target_id") != target_id
                    for key in receivers
                ),
                "elapsed_s": step - start,
            }
        events = []
        event_targets = {}
        for target_id, entity_ids in sorted(proposals.items()):
            self.wave += 1
            event = f"D{target_id}:W{self.wave}"
            event_targets[event] = target_id
            events.append({
                "ref": event,
                "original_roles": [state.key_by_id[entity_id] for entity_id in entity_ids],
                "queue_age_s": 0,
            })
        roles = []
        for key, (entity_id, observation, task) in lroles.items():
            own = observation["self"]
            point = own["position"]
            available = task.get("target_id") is None
            eligible = state.l_search_lane_guard.prior_eligible(key, available, lane_guard)
            if state.l_search_v5_joint_v42_enabled and state.map_tier == "H":
                eligible = eligible and key not in state.l_search_attack_ready_keys
            roles.append({
                "ref": key,
                "eligible": eligible,
                "remaining_time_s": observation.get("ultra_flight_budget", {}).get(
                    "scheduling_budget_s", max(0, 1800-step)
                ),
                "task_kind": "search" if available else "original",
                "original_event_refs": [] if available else ["committed:" + str(task["target_id"])],
                "distances_m": {
                    event: (
                        cooperative_runtime.distance(
                            [point["lon"], point["lat"]],
                            [self.targets[target_id].position.lon, self.targets[target_id].position.lat],
                        ) * state.l_strike_prior_distance_factor
                        + state.l_strike_prior_reserve_m
                    )
                    for event, target_id in event_targets.items()
                },
            })
        result = PRIOR.step_skill(
            {"events": events, "roles": roles, "feedback": feedback},
            self.prior_memory,
            PRIOR_PARAMETERS,
        )
        self.prior_memory = result["memory"]
        for event in self.prior_memory:
            self.prior_started.setdefault(event, step)
        for item in result["replacements"]:
            event = item["event_ref"]
            target_id = event_targets[event]
            target = self.targets[target_id]
            for key in item["roles"]:
                if not state.l_search_lane_guard.allow_replacement(key, lane_guard):
                    continue
                entity_id, _, task = lroles[key]
                assert task.get("target_id") is None
                task.update(
                    kind="attack",
                    target_id=target_id,
                    target_ref="D" + str(target_id),
                    binding="hidden_attack",
                    last_point=[target.position.lon, target.position.lat],
                    handoff_step=step,
                    handoff_event=event,
                )
                row = {
                    "step": step,
                    "group": self.key,
                    "entity_id": entity_id,
                    "role_ref": key,
                    "target_id": target_id,
                    "point": list(task["last_point"]),
                    "status": "prepared",
                }
                state.pending[entity_id] = row
                state.metrics["prior_dispatches"] += 1
            state.plan_events.append({
                "step": step,
                "group": self.key,
                "event": "hidden_handoff",
                "target_id": target_id,
                "receivers": item["roles"],
            })
        state.metrics["prior_transitions"] += len(result["transitions"])
        state.metrics["prior_deferred_proposals"] += len(events) - len(result["replacements"])


class EpisodeState:
    def __init__(self, map_name, seed, adapter, compiled, polygon):
        self.map_name = map_name
        self.map_tier = map_name[0]
        self.compact_observations = (
            self.map_tier == "H" and os.environ.get("CZ_COMPACT_EVALUATION") == "1"
        )
        self.communication_step = None
        self.communication_snapshots = {}
        self.track_snapshots = {}
        self.seed = seed
        self.adapter = adapter
        self.compiled = compiled
        self.plan = compiled["plan"]
        self.frontier_plan = compiled.get("frontier_plan", {"enabled": False})
        self.frontier_enabled = bool(self.frontier_plan.get("enabled", False))
        self.l_frontier_compression = compiled.get(
            "l_frontier_compression", {"enabled": False}
        )
        self.l_phase_v2e_enabled = bool(
            self.l_frontier_compression.get("enabled", False)
            and self.map_tier in ("E", "M")
        )
        self.l_phase_v2f_enabled = bool(
            os.environ.get("CZ_L_RECYCLE_INEFFECTIVE_V2F", "0") == "1"
            and self.l_phase_v2e_enabled
            and self.map_tier in ("E", "M")
        )
        self.l_phase_v2f_release_events = []
        self.frontier_deployment_by_key = {
            row["unit_key"]: row["deployment_m"]
            for row in self.frontier_plan.get("assignments", [])
            if row.get("role") == "L"
        }
        self.polygon = tuple(Position(*point) for point in polygon)
        self.max_steps = 3000
        self.key_by_id = {int(value): key for key, value in compiled["unit_ids"].items()}
        self.id_by_key = {key: value for value, key in self.key_by_id.items()}
        self.units = {unit["unit_key"]: unit for unit in self.plan["units"]}
        self.initial_ref_by_id = {int(value): key for key, value in compiled["target_ids"].items()}
        self.initial_id_by_ref = {value: key for key, value in self.initial_ref_by_id.items()}
        self.public_targets = initial_targets_from_observation(compiled["legacy_initial_observation"])
        self.agent_index = {entity_id: index for index, entity_id in enumerate(sorted(self.key_by_id))}
        self.groups = {}
        self.previous_groups = {}
        self.step = -1
        self.metrics = Counter()
        self.plan_events = []
        self.l_strike_events = []
        self.l_strike_audit_by_group = {}
        self.l_strike_v4_precision_enabled = (
            os.environ.get("CZ_L_STRIKE_V4_PRECISION", "0") == "1"
        )
        self.l_strike_v4_precision_distance_m = 5000.0
        self.l_strike_prior_distance_factor = 1.3 if self.l_strike_v4_precision_enabled else 1.0
        self.l_strike_prior_reserve_m = 12000.0 if self.l_strike_v4_precision_enabled else 0.0
        self.l_strike_v4_precision_seen = set()
        self.l_strike_v4_precision_events = []
        self.receipts = {}
        self.pending = {}
        self.refcount = 0
        self.motion = Motion(self.max_steps)
        self.ultra_flight = UltraFlight(os.environ.get("CZ_ULTRA_FLIGHT_V1", "0") == "1")
        self.strategic = StrategicOverlay()
        self.hp_memory = {}
        self.boundary_clamps = Counter()
        # 仅用于赛后归因；不参与任何动作选择或状态更新。
        self.boundary_clamp_by_target = {}
        self.boundary_max_distance_m = 0.0
        self.boundary_examples = []
        self.l_search_shadow = LSearchShadowRecorder(
            os.environ.get("CZ_L_SEARCH_SHADOW", "0") == "1"
        )
        self.l_search_v5_joint_v4_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V4", "0") == "1"
        )
        self.l_search_v5_joint_v41_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V41", "0") == "1"
        )
        self.l_search_v5_joint_v42_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V42", "0") == "1"
        )
        self.l_search_v5_joint_v43_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V43", "0") == "1"
        )
        self.l_search_v5_joint_v431_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V431", "0") == "1"
        )
        self.l_post_thrust_classifier_enabled = (
            os.environ.get("CZ_L_POST_THRUST_CLASSIFIER_V1", "0") == "1"
            and self.map_tier in ("E", "M")
        )
        self.l_post_thrust_soft_classifier_enabled = (
            os.environ.get("CZ_L_POST_THRUST_CLASSIFIER_V2", "0") == "1"
            and self.map_tier in ("E", "M")
        )
        self.l_search_coverage_v2b_enabled = (
            os.environ.get("CZ_L_SEARCH_COVERAGE_V2B", "0") == "1"
            and self.map_tier in ("E", "M")
        )
        self.l_strike_effective_commitment_v2c_enabled = (
            os.environ.get("CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2C", "0") == "1"
            and self.map_tier in ("E", "M")
        )
        self.l_strike_effective_commitment_v2d_enabled = (
            os.environ.get("CZ_L_STRIKE_EFFECTIVE_COMMITMENT_V2D", "0") == "1"
            and self.map_tier in ("E", "M")
        )
        if (
            self.l_strike_effective_commitment_v2d_enabled
            and not self.l_strike_effective_commitment_v2c_enabled
        ):
            raise ValueError("V2D requires the V2C effective-commitment base")
        if (
            self.l_post_thrust_classifier_enabled
            and self.l_post_thrust_soft_classifier_enabled
        ):
            raise ValueError("L post-thrust classifier V1 and V2 are mutually exclusive")
        self.l_search_lifecycle_enabled = (
            self.l_search_v5_joint_v43_enabled
            or self.l_search_v5_joint_v431_enabled
        )
        self.l_search_boundary_lifecycle = LSearchLifecycle(
            self.adapter,
            enabled=self.l_search_v5_joint_v431_enabled,
            boundary_margin_m=3000.0,
        )
        requested_v5 = os.environ.get("CZ_L_SEARCH_V5", "0") == "1"
        # J4 keeps J3's rolling high-coverage search on dense H maps.  E/M use
        # the proven V3 component-gap search so the scarce L force remains
        # available for strike conversion.
        self.l_search_v5_enabled = requested_v5 and (
            not (
                self.l_search_v5_joint_v4_enabled
                or self.l_search_v5_joint_v41_enabled
                or self.l_search_v5_joint_v42_enabled
                or self.l_search_v5_joint_v43_enabled
                or self.l_search_v5_joint_v431_enabled
            )
            or self.map_tier == "H"
        )
        l_units = [unit for unit in self.plan["units"] if unit["role"] == "L"]
        lane_count = max(1, int(self.plan.get("search", {}).get("lane_count", 1)))
        reserve_count = (
            2
            if (
                (
                    self.l_search_v5_joint_v4_enabled
                    or self.l_search_v5_joint_v41_enabled
                    or self.l_search_v5_joint_v42_enabled
                    or self.l_search_v5_joint_v43_enabled
                    or self.l_search_v5_joint_v431_enabled
                )
                and self.map_tier in ("E", "M")
            )
            or ((self.l_search_v5_joint_v42_enabled
                 or self.l_search_v5_joint_v43_enabled
                 or self.l_search_v5_joint_v431_enabled)
                and self.map_tier == "H")
            else 0
        )
        reserve_ranked = sorted(
            l_units,
            key=lambda unit: (
                bool(unit["task"].get("search_keeper", False)),
                abs(int(unit["task"].get("lane", 0)) - (lane_count - 1) / 2),
                unit["unit_key"],
            ),
        )
        self.l_search_attack_ready_keys = frozenset(
            unit["unit_key"] for unit in reserve_ranked[:reserve_count]
        )
        self.l_search_lane_guard = LaneSearchGuard(
            self.plan,
            enabled=os.environ.get("CZ_L_SEARCH_V1_LANE_GUARD", "0") == "1"
                or self.l_search_v5_enabled
                or (
                    self.l_search_lifecycle_enabled
                    and not self.l_search_v5_joint_v431_enabled
                ),
            release_completed=self.l_search_v5_enabled or self.l_search_lifecycle_enabled,
            distance_fn=cooperative_runtime.distance,
        )
        self.l_search_v5_joint_v2_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V2", "0") == "1"
        )
        self.l_search_v5_joint_v3_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT_V3", "0") == "1"
        )
        self.l_search_v5_joint_enabled = (
            os.environ.get("CZ_L_SEARCH_V5_JOINT", "0") == "1"
            or self.l_search_v5_joint_v2_enabled
            or self.l_search_v5_joint_v3_enabled
            or self.l_search_v5_joint_v4_enabled
            or self.l_search_v5_joint_v41_enabled
            or self.l_search_v5_joint_v42_enabled
            or self.l_search_v5_joint_v43_enabled
            or self.l_search_v5_joint_v431_enabled
        )
        self.l_search_discovery_capacity = []
        repair_class = RollingCoverageRepair if self.l_search_v5_enabled else ComponentGapRepair
        repair_options = {
            "enabled": os.environ.get("CZ_L_SEARCH_V1_GAP_REPAIR", "0") == "1",
            "reserved_keys": self.l_search_attack_ready_keys,
        }
        if repair_class is ComponentGapRepair:
            repair_options.update(
                conservative_coverage=self.l_search_coverage_v2b_enabled,
                repeat_components=self.l_search_coverage_v2b_enabled,
                repeat_cooldown_steps=50,
                split_oversized_holes=self.l_search_coverage_v2b_enabled,
                powered_deadline_step=(
                    700 if self.l_search_coverage_v2b_enabled else None
                ),
                max_assignments=(24 if self.l_search_coverage_v2b_enabled else 12),
                assignments_per_component=(
                    2 if self.l_search_coverage_v2b_enabled else 3
                ),
                trigger_progress=(
                    0.45 if self.l_search_coverage_v2b_enabled else 0.55
                ),
                extraction_corridor_priority=(
                    self.l_strike_effective_commitment_v2d_enabled
                ),
                extraction_priority_steps=250,
            )
        self.l_search_gap_repair = repair_class(self.adapter, **repair_options)
        self.l_attack_turn_events = []
        self.m_target_counts = Counter()
        for unit in self.plan["units"]:
            task = unit["task"]
            if unit["role"] == "M" and task["kind"] == "attack":
                self.m_target_counts[self.initial_id_by_ref[task["target_ref"]]] += 1
        self.hp_bindings = self._hp_bindings()
        from .j12_selector import configure
        configure(self)
        from . import j17_selector
        j17_selector.configure(self)
        if "native_opening_plan" in compiled:
            from . import j15_reserve
            replacements = j15_reserve.propose(self.plan, ["double"])["double"]
            j15_reserve.apply(compiled, replacements)
            from . import j17_mesh
            if j17_mesh.eligible(compiled):
                extra = j17_mesh.propose(self.plan, ["all_left_two"])
                j17_mesh.apply(compiled, extra["all_left_two"])
            from . import j19_gaps
            if j19_gaps.eligible(compiled):
                handoffs = j19_gaps.propose(self.plan, ["odd_second_1"])
                j19_gaps.apply(compiled, handoffs["odd_second_1"])
        if self.compiled.get("j22_stage"):
            from . import j22_stage
            j22_stage.configure(self)
        if self.compiled.get("j23_sky"):
            from . import j23_sky
            j23_sky.configure(self)
        if self.compiled.get("j23_near"):
            from . import j23_near
            j23_near.configure(self)
        if self.compiled.get("j24_transfer"):
            from . import j24_transfer
            j24_transfer.configure(self)
        if self.compiled.get("j25_roles"):
            from . import j25_roles
            j25_roles.configure(self)
        if self.compiled.get("j26_edge"):
            from . import j26_edge
            j26_edge.configure(self)
        if self.compiled.get("j27_relay"):
            from . import j27_relay
            j27_relay.configure(self)
        if self.compiled.get("j28_scout"):
            from . import j28_scout
            j28_scout.configure(self)
        from . import j29_coast
        rule29 = {'long': 'pull_keep'}.get(j29_coast.domain(self.compiled))
        if rule29:
            cfg29 = j29_coast.propose(self.compiled, [rule29], self.adapter)[rule29]
            j29_coast.configure(self, cfg29)
        from . import j30_cross
        rule30 = {'spread': 'align_75'}.get(j30_cross.domain(self.compiled))
        if rule30:
            cfg30 = j30_cross.propose(self.compiled, [rule30], self.adapter)[rule30]
            j30_cross.configure(self, cfg30)
        if self.compiled.get("j31_horizon"):
            from . import j31_horizon
            j31_horizon.configure(self)

    def _hp_bindings(self):
        targets = {target["ref"]: target for target in self.plan["public_targets"]}
        bindings = {}
        for unit in self.plan["units"]:
            task = unit["task"]
            reference = task.get("target_ref")
            role = unit["role"]
            target_type = targets.get(reference, {}).get("type")
            if task["kind"] == "attack" and (
                (role == "H" and target_type == 9600)
                or (role == "M" and target_type == 9400)
            ):
                entity_id = int(self.compiled["unit_ids"][unit["unit_key"]])
                bindings[entity_id] = {
                    "unit_id": entity_id,
                    "unit": unit["unit_key"],
                    "target_id": int(self.compiled["target_ids"][reference]),
                    "target": reference,
                    "role": role,
                    "public_position": list(targets[reference]["position"]),
                }
        return bindings

    def observation(self, observation):
        records = observation["self"].get("commRangeInfo")
        shared = isinstance(records, MappingProxyType)
        if not self.compact_observations and not shared:
            return self.adapter.observation(observation)
        if self.communication_step != observation["step"]:
            self.communication_snapshots.clear()
            self.track_snapshots.clear()
            self.communication_step = observation["step"]
        records = {} if records is None else records
        members = id(records) if shared else tuple(records)
        cached = self.communication_snapshots.get(members)
        if cached is None or (cached[0] is not records and cached[0] != records):
            cached = (records, SharedSnapshot(self.adapter.convert_communications(records)))
            self.communication_snapshots[members] = cached
        return self.adapter.observation(observation, cached[1], self.track_snapshots)

    def configure_agent(self, agent):
        self.refcount += 1
        unit = self.units[self.key_by_id[agent.entity_id]]
        agent.agent_index = self.agent_index[agent.entity_id]
        agent.task = copy.deepcopy(unit["task"])
        agent.task.setdefault("binding", unit.get("binding", "primary"))
        if agent.task["kind"] == "attack":
            agent.task["target_id"] = self.initial_id_by_ref[agent.task["target_ref"]]
        else:
            agent.task.update(target_id=None, waypoint_index=0)

    def receive(self, entity_id, observation, task):
        peers = {int(value) for value in (observation["self"].get("commRangeInfo") or {})} | {entity_id}
        if not peers <= set(self.key_by_id):
            raise ValueError("Unknown member in engine communication group")
        key = tuple(sorted(peers))
        step = int(observation["step"])
        if step != self.step:
            self.previous_groups = self.groups
            self.groups = {}
            self.step = step
        group = self.groups.get(key)
        if group is None:
            group = self.previous_groups.get(key) or Group(self, key)
            self.groups[key] = group
        group.receive(observation, task)
        return group

    def acknowledge(self, entity_id, point):
        row = self.pending.get(entity_id)
        if row and row["status"] == "emitted" and max(abs(a - b) for a, b in zip(point, row["point"])) < 1e-7:
            row["status"] = "native_return"
            self.receipts[entity_id] = {"ack_step": row["step"], "ack_target": row["target_id"]}
            del self.pending[entity_id]
            self.metrics["native_returns"] += 1

    def _legal_context(self, agent, binding):
        observation = agent.legacy_observation
        own = observation["self"]
        position = own["position"]
        tracks = own.get("detectInfo") or {}
        target_id = binding["target_id"]
        raw = tracks.get(target_id, tracks.get(str(target_id)))
        track = None
        source_id = None
        if raw is not None:
            lla, stamp = field(raw, "lla"), field(raw, "time")
            if lla is not None and stamp is not None:
                track = {
                    "position": [float(field(lla, axis)) for axis in ("x", "y", "z")],
                    "timestamp_s": float(stamp) / 1000.0,
                }
                source_id = field(raw, "detect_from")
                source_id = None if source_id is None else int(source_id)
        hids, mids, peer_h, peer_m = [], [], [], []
        for entity_id, (peer_observation, task) in agent.group.reports.items():
            peer_target = task.get("target_id")
            entity_type = int(peer_observation["self"]["type"])
            peer_position = peer_observation["self"]["position"]
            point = [peer_position["lon"], peer_position["lat"], peer_position["alt"]]
            if entity_type == 21000 and peer_target in self.initial_ref_by_id:
                if self.plan_target_type(peer_target) == 9600:
                    target_position = self.plan_target_position(peer_target)
                    mean_latitude = math.radians((point[1] + target_position[1]) / 2.0)
                    peer_h.append({
                        "id": int(entity_id),
                        "target_id": int(peer_target),
                        "position": point,
                        "distance_to_target_m": math.hypot(
                            (point[0] - target_position[0]) * 111320.0 * math.cos(mean_latitude),
                            (point[1] - target_position[1]) * 110570.0,
                        ),
                    })
                if peer_target == target_id:
                    hids.append(int(entity_id))
            elif entity_type == 21001:
                if peer_target == target_id:
                    mids.append(int(entity_id))
                peer_m.append({
                    "id": int(entity_id),
                    "position": point,
                    "donor": self.m_target_counts.get(peer_target, 0) >= 7,
                })
        sentry_tracks = {}
        for candidate_id, reference in self.initial_ref_by_id.items():
            if self.plan_target_type(candidate_id) != 9600:
                continue
            value = tracks.get(candidate_id, tracks.get(str(candidate_id)))
            if value is None:
                continue
            lla, stamp = field(value, "lla"), field(value, "time")
            if lla is not None and stamp is not None:
                sentry_tracks[str(candidate_id)] = {
                    "position": [float(field(lla, axis)) for axis in ("x", "y", "z")],
                    "timestamp_s": float(stamp) / 1000.0,
                }
        nearest = None
        for item in tracks.values():
            if int(field(item, "entity_type", -1)) != 24000:
                continue
            lla = field(item, "lla")
            if lla is None:
                continue
            track_lon, track_lat = float(field(lla, "x")), float(field(lla, "y"))
            mean_latitude = math.radians((position["lat"] + track_lat) / 2.0)
            distance = math.hypot(
                (position["lon"] - track_lon) * 111320.0 * math.cos(mean_latitude),
                (position["lat"] - track_lat) * 110570.0,
            )
            nearest = distance if nearest is None else min(nearest, distance)
        return {
            "role": binding["role"],
            "binding_matches": agent.task.get("target_id") == target_id,
            "step": int(observation["step"]),
            "time_s": int(observation["step"]) + OWN_INITIAL_CLOCK_S,
            "unit_id": int(agent.entity_id),
            "target_id": target_id,
            "position": [position["lon"], position["lat"], position["alt"]],
            "own_track": track,
            "satellite_active": bool(observation.get("is_using_satellite", False)),
            "track_source_id": source_id,
            "relay_verified": source_id in hids if source_id is not None else False,
            "same_target_h_ids": hids,
            "same_target_h_count": len(hids),
            "same_target_m_count": len(mids),
            "peer_h": peer_h,
            "peer_m": peer_m,
            "sentry_tracks": sentry_tracks,
            "nearest_interceptor_m": nearest,
            "public_track": {"position": binding["public_position"]},
            "map_bounds": [
                min(point.lon for point in self.polygon),
                max(point.lon for point in self.polygon),
                min(point.lat for point in self.polygon),
                max(point.lat for point in self.polygon),
            ],
        }

    def plan_target_type(self, target_id):
        reference = self.initial_ref_by_id[target_id]
        return next(target["type"] for target in self.plan["public_targets"] if target["ref"] == reference)

    def plan_target_position(self, target_id):
        reference = self.initial_ref_by_id[target_id]
        return next(target["position"] for target in self.plan["public_targets"] if target["ref"] == reference)

    def apply_hp(self, agent, actions):
        binding = self.hp_bindings.get(agent.entity_id)
        if binding is None:
            return actions
        context = self._legal_context(agent, binding)
        prior = copy.deepcopy(self.hp_memory.get(agent.entity_id, {}))
        decision, self.hp_memory[agent.entity_id] = HP.step(context, prior)
        maneuver = [index for index, action in enumerate(actions) if action[0] == 0]
        target = [
            index for index, action in enumerate(actions)
            if action[0] == 4 and int(action[2]) == binding["target_id"]
        ]
        assert len(maneuver) == 1
        result = actions.copy()
        if decision["waypoint"]["action"] == "WAYPOINT" and len(target) == 1:
            result[target[0]] = [2, agent.entity_id, *decision["waypoint"]["point"]]
            self.metrics["hp_waypoint"] += 1
        if decision["clear_maneuver"] and result[maneuver[0]][2] != 0:
            result[maneuver[0]][2] = 0.0
            agent.set_acc_z_z = 0
            self.metrics["hp_clear_maneuver"] += 1
        self.metrics["hp_observations"] += 1
        return result

    def translate_waypoint(self, agent, old_point, source, *, target_id=None):
        raw_x, raw_y = self.adapter.to_new_point(old_point)
        x, y = self.adapter.bound_new_point((raw_x, raw_y))
        if x != raw_x or y != raw_y:
            distance = math.hypot(x - raw_x, y - raw_y)
            self.metrics["public_waypoint_clamps"] += 1
            self.boundary_clamps[source] += 1
            if target_id is not None:
                row = self.boundary_clamp_by_target.setdefault(int(target_id), {
                    "count": 0,
                    "first_step": int(agent.legacy_observation["step"]),
                    "last_step": int(agent.legacy_observation["step"]),
                    "max_projection_distance_m": 0.0,
                    "unit_ids": set(),
                })
                row["count"] += 1
                row["last_step"] = int(agent.legacy_observation["step"])
                row["max_projection_distance_m"] = max(row["max_projection_distance_m"], distance)
                row["unit_ids"].add(int(agent.entity_id))
            self.boundary_max_distance_m = max(self.boundary_max_distance_m, distance)
            if len(self.boundary_examples) < 20:
                self.boundary_examples.append({
                    "step": int(agent.legacy_observation["step"]),
                    "entity_id": int(agent.entity_id),
                    "role": KIND[int(agent.legacy_observation["self"]["type"])],
                    "source": source,
                    "target_id": target_id,
                    "legacy_point": [float(value) for value in old_point],
                    "raw_cartesian_point": [float(raw_x), float(raw_y)],
                    "submitted_cartesian_point": [float(x), float(y)],
                    "projection_distance_m": distance,
                })
        return x, y

    def decide(self, agent):
        observation = agent.legacy_observation
        step = int(observation["step"])
        group = agent.group.prepare(step)
        if agent.launch_step < 0:
            agent.launch_step = step
        _, task = group.reports[agent.entity_id]
        agent.task = copy.deepcopy(task)
        actions = []
        command = group.actions.get(agent.entity_id)
        if command:
            actions.append(command)
            pending = self.pending.get(agent.entity_id)
            if pending and command[0] == 4 and int(command[2]) == pending["target_id"]:
                pending["status"] = "emitted"
        if agent.entity_id in group.satellite_requests:
            actions.append([3, agent.entity_id, 0, 0])
            agent.task["satellite_requested_step"] = step
            self.metrics["satellite_requests"] += 1
        position = observation["self"]["position"]
        goal = agent.task.get("last_point") or [position["lon"], position["lat"]]
        motion = self.motion.action(agent, goal)
        target_id = agent.task.get("target_id")
        target = group.targets.get(target_id)
        if (
            (
                self.l_search_v5_joint_v4_enabled
                or self.l_search_v5_joint_v41_enabled
                or self.l_search_v5_joint_v42_enabled
            )
            and self.map_tier in ("E", "M")
            and KIND[int(observation["self"]["type"])] == "L"
            and target is not None
            and int(target.entity_type) == 9500
        ):
            distance = cooperative_runtime.distance(
                [position["lon"], position["lat"]],
                [target.position.lon, target.position.lat],
            )
            phase_target = agent.task.get("l_attack_phase_target")
            if phase_target != int(target_id):
                agent.task.update(
                    l_attack_phase="turn",
                    l_attack_phase_target=int(target_id),
                    l_attack_phase_step=step,
                    l_attack_initial_distance_m=distance,
                    l_attack_best_distance_m=distance,
                )
                self.l_attack_turn_events.append({
                    "event": "turn_started",
                    "step": step,
                    "entity_id": int(agent.entity_id),
                    "target_id": int(target_id),
                    "distance_m": distance,
                })
            best = min(float(agent.task.get("l_attack_best_distance_m", distance)), distance)
            agent.task["l_attack_best_distance_m"] = best
            elapsed = step - int(agent.task.get("l_attack_phase_step", step))
            converged = best <= float(agent.task["l_attack_initial_distance_m"]) - 300.0
            if agent.task.get("l_attack_phase") == "turn" and (converged or elapsed >= 30):
                agent.task["l_attack_phase"] = "attack"
                self.l_attack_turn_events.append({
                    "event": "turn_completed" if converged else "turn_timeout",
                    "step": step,
                    "entity_id": int(agent.entity_id),
                    "target_id": int(target_id),
                    "distance_m": distance,
                    "best_distance_m": best,
                })
            nearby_interceptor = False
            for track in (observation["self"].get("detectInfo") or {}).values():
                if int(track.get("entity_type", -1)) != 24000:
                    continue
                lla = track.get("lla") or {}
                threat_distance = cooperative_runtime.distance(
                    [position["lon"], position["lat"]],
                    [float(lla.get("x", position["lon"])), float(lla.get("y", position["lat"]))],
                )
                if threat_distance <= 8000.0:
                    nearby_interceptor = True
                    break
            if (
                self.l_search_v5_joint_v4_enabled
                and agent.task.get("l_attack_phase") == "turn"
                and not nearby_interceptor
            ):
                overridden = float(motion[2]) != 0.0
                motion[2] = 0.0
                agent.set_acc_z_z = 0
                self.metrics["l_attack_turn_guidance_steps"] += 1
                self.metrics["l_attack_turn_motion_overrides"] += int(overridden)
        if (
            self.l_strike_v4_precision_enabled
            and KIND[int(observation["self"]["type"])] == "L"
            and target is not None
            and int(target.entity_type) == 9500
        ):
            terminal_distance = cooperative_runtime.distance(
                [position["lon"], position["lat"]],
                [target.position.lon, target.position.lat],
            )
            if terminal_distance <= self.l_strike_v4_precision_distance_m:
                overridden = float(motion[2]) != 0.0
                motion[2] = 0.0
                agent.set_acc_z_z = 0
                self.metrics["l_strike_v4_precision_steps"] += 1
                self.metrics["l_strike_v4_precision_nonzero_overrides"] += int(overridden)
                identity = (int(agent.entity_id), int(target_id))
                if identity not in self.l_strike_v4_precision_seen:
                    self.l_strike_v4_precision_seen.add(identity)
                    self.l_strike_v4_precision_events.append({
                        "step": step,
                        "entity_id": int(agent.entity_id),
                        "unit_key": self.key_by_id[int(agent.entity_id)],
                        "target_id": int(target_id),
                        "distance_m": terminal_distance,
                    })
        actions.append(motion)
        legacy = np.asarray(actions, dtype=np.float64).reshape(-1, 4)
        legacy = self.apply_hp(agent, legacy)
        translated = []
        acknowledgement = None
        for action in legacy:
            action_type, entity_id, value, other = action.tolist()
            if action_type == 4:
                target_id = int(value)
                target = group.targets.get(target_id)
                if target is None:
                    continue
                old_point = [target.position.lon, target.position.lat]
                x, y = self.translate_waypoint(
                    agent, old_point, "legacy_target_coordinate", target_id=target_id
                )
                translated.append([1, entity_id, x, y])
                acknowledgement = self.adapter.to_old_point([x, y, 0.0])[:2]
            elif action_type == 2:
                old_point = [value, other]
                x, y = self.translate_waypoint(agent, old_point, "legacy_waypoint")
                translated.append([1, entity_id, x, y])
                acknowledgement = self.adapter.to_old_point([x, y, 0.0])[:2]
            elif action_type == 3:
                translated.append([2, entity_id, 0, 0])
            elif action_type == 0:
                translated.append([3, entity_id, value, 0])
            else:
                raise ValueError(f"Unsupported frozen action {action_type}")
        if self.ultra_flight.enabled and int(observation['self']['type']) == 21000:
            public = agent.public_observation
            final_goal = getattr(agent, 'ultra_last_goal', None)
            prediction = {'prediction': 'no_target_coordinate_action'}
            # HP may replace the target action with its own waypoint. Preserve
            # that intent: predict only the original target-coordinate action.
            target_action = any(int(row[0]) == 4 for row in legacy)
            for row in translated:
                if int(row[0]) != 1:
                    continue
                final_goal = row[2:4]
                if target_action:
                    final_goal, prediction = self.ultra_flight.predict_goal(
                        public, agent.task.get('target_id'), final_goal,
                        self.adapter.bound_new_point,
                    )
                    row[2:4] = final_goal
                agent.ultra_last_goal = list(final_goal)
            if final_goal is not None:
                for row in translated:
                    if int(row[0]) == 3:
                        row[2], gate = self.ultra_flight.h_motion(public, final_goal, row[2])
                        agent.set_acc_z_z = int(row[2])
                        self.ultra_flight.record(os.environ.get('CZ_OUTPUT_DIR'), dict(
                            role='H', step=step, entity_id=agent.entity_id,
                            target_id=agent.task.get('target_id'),
                            public_position_m=vector(public['self']['pos']),
                            public_velocity_mps=vector(public['self'].get('vel')),
                            stage=public['self'].get('stage'), goal_m=final_goal,
                            prediction=prediction, motion=gate,
                        ))
        if acknowledgement is not None:
            self.acknowledge(agent.entity_id, acknowledgement)
        self.metrics["translated_rows"] += len(translated)
        return np.asarray(translated, dtype=np.float64).reshape(-1, 4)

    def close_agent(self):
        self.refcount -= 1
        if self.refcount:
            return
        output = os.environ.get("CZ_OUTPUT_DIR")
        if not output:
            return
        self.ultra_flight.close()
        self.l_search_shadow.write(
            Path(output) / "l_search_shadow.jsonl.gz",
            map_name=self.map_name,
            seed=self.seed,
            map_bounds=(
                self.adapter.x_min,
                self.adapter.x_max,
                self.adapter.y_min,
                self.adapter.y_max,
            ),
        )
        path = Path(output) / "cz_adapter_audit.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": "complete",
            "map": self.map_name,
            "seed": self.seed,
            "choice": CHOICES[self.map_name],
            "interface_only": not (self.ultra_flight.enabled or self.frontier_enabled),
            "ultra_flight": self.ultra_flight.audit(),
            "frontier_plan": self.frontier_plan,
            "official_object_address_order_retained": True,
            "algorithm": {
                "opening": "pku_initial_astra_v2",
                "strategic": "frozen merged selector",
                "hp": "frozen chronological tree",
                "motion": "V12-R3 mission_v12",
                "satellite_schedule_changed": self.frontier_enabled,
            },
            "model_sha256": _sha(APP / "r3/model.pt"),
            "counts": dict(self.metrics),
            "motion_calls": dict(self.motion.calls),
            "motion_nonzero": dict(self.motion.nonzero),
            "motion_audit": dict(self.motion.audit),
            "strategic_stats": dict(self.strategic.stats),
            "strategic_event": self.strategic.strategy,
            "pending_prior_receipts": len(self.pending),
            "l_search_shadow": {
                "enabled": self.l_search_shadow.enabled,
                "records": len(self.l_search_shadow.rows),
                "fed_back_to_policy": False,
            },
            "l_search_v1_route_override": self.compiled["l_search_v1_route_override"],
            "l_search_v1_lane_guard": self.l_search_lane_guard.audit(),
            "l_search_v1_gap_repair": self.l_search_gap_repair.audit(),
            "l_lifecycle": {
                "enabled": self.l_search_lifecycle_enabled,
                "boundary_release_enabled": self.l_search_v5_joint_v431_enabled,
                "policy": (
                    "primary_search -> strike_ready -> debt_attack or legal_gap_repair"
                ),
                "uses_hidden_target_truth": False,
                "height_feedback_to_policy": False,
                "finished_route_keys": sorted(
                    self.l_search_lane_guard.finished_routes
                ),
                "boundary": self.l_search_boundary_lifecycle.audit(),
                "strike_ready_keys": sorted(
                    self.l_search_lane_guard.finished_routes
                    | self.l_search_boundary_lifecycle.strike_ready_keys
                ),
                "transition_counts": {
                    key.removeprefix("l_lifecycle_transition_"): value
                    for key, value in sorted(self.metrics.items())
                    if key.startswith("l_lifecycle_transition_")
                },
            },
            "l_search_v5": {"enabled":self.l_search_v5_enabled,
                "requested": os.environ.get("CZ_L_SEARCH_V5", "0") == "1",
                "joint_search_strike_enabled":self.l_search_v5_joint_enabled,
                "joint_v2_enabled": self.l_search_v5_joint_v2_enabled,
                "joint_v3_enabled": self.l_search_v5_joint_v3_enabled,
                "joint_v4_enabled": self.l_search_v5_joint_v4_enabled,
                "joint_v41_enabled": self.l_search_v5_joint_v41_enabled,
                "joint_v42_enabled": self.l_search_v5_joint_v42_enabled,
                "joint_v43_enabled": self.l_search_v5_joint_v43_enabled,
                "joint_v431_enabled": self.l_search_v5_joint_v431_enabled,
                "lifecycle_enabled": self.l_search_lifecycle_enabled,
                "map_tier": self.map_tier,
                "profile": (
                    "dense_h_j431_boundary_lifecycle_debt"
                    if self.l_search_v5_joint_v431_enabled and self.map_tier == "H"
                    else "sparse_em_j431_boundary_lifecycle_debt"
                    if self.l_search_v5_joint_v431_enabled
                    else
                    "dense_h_j43_lifecycle_debt"
                    if self.l_search_v5_joint_v43_enabled and self.map_tier == "H"
                    else "sparse_em_j43_lifecycle_debt"
                    if self.l_search_v5_joint_v43_enabled
                    else
                    "dense_h_j42"
                    if self.l_search_v5_joint_v42_enabled and self.map_tier == "H"
                    else "dense_h_j3" if (
                        self.l_search_v5_joint_v4_enabled
                        or self.l_search_v5_joint_v41_enabled
                    ) and self.map_tier == "H"
                    else "sparse_em_v3_search_conservative_strike"
                    if self.l_search_v5_joint_v41_enabled or self.l_search_v5_joint_v42_enabled
                    else "sparse_em_v3_search_fast_strike" if self.l_search_v5_joint_v4_enabled
                    else "legacy"
                ),
                "attack_ready_keys": sorted(self.l_search_attack_ready_keys),
                "discovery_capacity":self.l_search_discovery_capacity,
                "capacity_scope":"first receipt per component; nominal straight-line feasibility only"},
            "l_strike_v3": {
                "enabled": os.environ.get("CZ_L_STRIKE_V3", "0") == "1",
                "scope": "L-only legal component observations",
                "uses_hidden_target_truth": False,
                "uses_target_health": False,
                "prior_handoff_events": self.plan_events,
                "events": self.l_strike_events,
                "groups": self.l_strike_audit_by_group,
                "turn_events": self.l_attack_turn_events,
            },
            "l_post_thrust_classifier": {
                "enabled": self.l_post_thrust_classifier_enabled,
                "mode": "hard_v1" if self.l_post_thrust_classifier_enabled else "off",
                "map_tier": self.map_tier,
                "scope": "L dark-target dispatch only; original J4.3.1 deployment and search routes",
                "uses_hidden_target_truth": False,
                "normal_dispatch_before_step": 600,
                "powered_completion_deadline_step": 700,
                "coast_policy": "nonnegative heading cosine and 10/5/3 km age envelope",
                "state_metrics": {
                    key: value for key, value in sorted(self.metrics.items())
                    if key.startswith("l_phase_")
                },
            },
            "l_post_thrust_soft_classifier": {
                "enabled": self.l_post_thrust_soft_classifier_enabled,
                "mode": "soft_v2" if self.l_post_thrust_soft_classifier_enabled else "off",
                "map_tier": self.map_tier,
                "scope": (
                    "L dark-target effective-commitment ordering; prior unit nominations audit-only"
                    if self.l_strike_effective_commitment_v2c_enabled
                    else "L dark-target candidate ordering only; J4.3.1 prior dispatch retained"
                ),
                "uses_hidden_target_truth": False,
                "prior_dispatch_preserved": (
                    not self.l_strike_effective_commitment_v2c_enabled
                ),
                "rejects_lifetime_feasible_candidates": False,
                "powered_preference": "finish major turn before step 700",
                "coast_preference": "aligned candidate inside 10/5/3 km envelope",
            },
            "l_search_coverage_v2b": {
                "enabled": self.l_search_coverage_v2b_enabled,
                "map_tier": self.map_tier,
                "scope": "legal own-L 3D swept coverage only",
                "uses_hidden_target_truth": False,
                "dark_commitment_reserve_per_legal_target": (
                    2 if self.l_search_coverage_v2b_enabled else 3
                ),
                "powered_repair_deadline_step": (
                    700 if self.l_search_coverage_v2b_enabled else None
                ),
            },
            "l_phase_v2e": {
                "enabled": self.l_phase_v2e_enabled,
                "map_tier": self.map_tier,
                "scope": "E/M L deployment depth and component repair reserve only",
                "uses_hidden_target_truth": False,
                "deployment": self.l_frontier_compression,
                "component_free_search_reserve": (
                    3 if self.l_phase_v2e_enabled else 0
                ),
                "discovery_capacity_audited": self.l_phase_v2e_enabled,
                "state_metrics": {
                    key: value for key, value in sorted(self.metrics.items())
                    if key.startswith("l_search_gap_repair_component_free_reserve")
                },
            },
            "l_phase_v2f": {
                "enabled": self.l_phase_v2f_enabled,
                "map_tier": self.map_tier,
                "scope": "release only 20-step no-effective-approach L commitments",
                "uses_hidden_target_truth": False,
                "preserves_dispatch_ledger": True,
                "preserves_two_hit_debt": True,
                "released_unit_resumes_existing_search_route": True,
                "release_reasons": ["no_effective_approach"],
                "events": self.l_phase_v2f_release_events,
                "state_metrics": {
                    key: value for key, value in sorted(self.metrics.items())
                    if key.startswith("l_phase_v2f_")
                },
            },
            "l_strike_effective_commitment_v2c": {
                "enabled": self.l_strike_effective_commitment_v2c_enabled,
                "map_tier": self.map_tier,
                "scope": "legal L dark-target dispatch only",
                "uses_hidden_target_truth": False,
                "legal_target_track_preserved": True,
                "prior_unit_proposal_used_for_binding": False,
                "prior_unit_binding_preserved": False,
                "selection_evidence": [
                    "own_position", "own_velocity", "remaining_life", "legal_target_track"
                ],
                "hard_candidate_rejection": False,
                "state_metrics": {
                    key: value for key, value in sorted(self.metrics.items())
                    if key.startswith("l_effective_commitment_")
                },
            },
            "l_strike_effective_commitment_v2d": {
                "enabled": self.l_strike_effective_commitment_v2d_enabled,
                "map_tier": self.map_tier,
                "scope": "legal L dark-target approach confirmation and followup gating",
                "uses_hidden_target_truth": False,
                "approach_confirmation_window_steps": 20,
                "approach_confirmation_minimum_progress_m": 250.0,
                "replacement_deadline_step": 700,
                "post_thrust_followup_heading_cosine_minimum": 0.25,
                "post_thrust_followup_distance_envelopes_m": {
                    "700_849": 10000,
                    "850_949": 5000,
                    "950_plus": 3000,
                },
                "followup_budget_unchanged": 2,
                "search_corridor_priority_uses_actual_coverage": True,
            },
            "l_strike_v4_precision": {
                "enabled": self.l_strike_v4_precision_enabled,
                "scope": "L dark-target terminal phase only",
                "distance_threshold_m": self.l_strike_v4_precision_distance_m,
                "clears_vertical_acceleration": True,
                "prior_distance_factor": self.l_strike_prior_distance_factor,
                "prior_reserve_m": self.l_strike_prior_reserve_m,
                "uses_hidden_target_truth": False,
                "events": self.l_strike_v4_precision_events,
            },
            "new_public_interface": {
                "input_scope": "per-agent public initial state and isolated runtime observation",
                "communication_scope": "current commRangeInfo connected component",
                "output_action_types": [1, 2, 3],
                "target_id_actions_emitted": 0,
                "waypoint_boundary_projection": "clip final submitted coordinate only; retain true internal track",
                "clamp_counts": dict(self.boundary_clamps),
                "clamp_by_target": {
                    str(target_id): {
                        **{key: value for key, value in row.items() if key != "unit_ids"},
                        "unit_ids": sorted(row["unit_ids"]),
                    }
                    for target_id, row in sorted(self.boundary_clamp_by_target.items())
                },
                "max_projection_distance_m": self.boundary_max_distance_m,
                "examples": self.boundary_examples,
            },
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def _compile_from_deployment(observation, map_name, adapter):
    counts = Counter(int(entity["type"]) for entity in observation["entities"].values())
    polygon = [adapter.to_old_point([point[0], point[1], 3000.0])[:2] for point in observation["coordinates"]]
    public = []
    target_rows = []
    for raw_id, entity in observation["public_targets"].items():
        old = adapter.to_old_point(entity["pos"])
        target_rows.append((int(entity["type"]), old[0], old[1], int(raw_id), entity, old))
    target_rows.sort()
    target_ids = {}
    for index, (_, _, _, target_id, entity, old) in enumerate(target_rows, 1):
        reference = f"T{index:03d}"
        target_ids[reference] = target_id
        public.append({
            "ref": reference,
            "type": int(entity["type"]),
            "position": {"x": old[0], "y": old[1], "z": old[2]},
            "initial_health": float(entity["health"]),
        })
    case = {
        "map_bounds": adapter.old_map_area,
        "deployment": {
            "coordinates": [polygon],
            "coordinatesHM": [polygon],
            "altitude": 3000.0,
            "mode": "free",
        },
        "own_inventory": [
            {"role": role, "type": entity_type, "count": counts[entity_type], "initial_health_values": []}
            for entity_type, role in KIND.items()
        ],
        "public_targets": public,
    }
    choice = CHOICES[map_name]
    plan = compile_plan(case, choice)
    plan, l_frontier_compression = apply_l_frontier_compression(
        plan,
        observation,
        adapter,
        enabled=os.environ.get("CZ_L_PHASE_V2E", "0") == "1",
        maximum_depth_m=10_000.0,
    )
    if os.environ.get("CZ_ULTRA_FRONTIER_V1", "0") == "1":
        plan, frontier_plan = apply_frontier_plan(plan, observation, adapter)
    else:
        frontier_plan = {
            "enabled": False,
            "uses_hidden_target_truth": False,
            "reason": "CZ_ULTRA_FRONTIER_V1 is disabled",
        }
    unit_ids = {}
    for entity_type, role in KIND.items():
        entity_ids = sorted(
            int(entity_id) for entity_id, entity in observation["entities"].items()
            if int(entity["type"]) == entity_type
        )
        keys = sorted(unit["unit_key"] for unit in plan["units"] if unit["role"] == role)
        if len(keys) != len(entity_ids):
            raise ValueError(f"Planner inventory mismatch for {role}: {len(keys)} != {len(entity_ids)}")
        unit_ids.update(dict(zip(keys, entity_ids)))
    legacy_entities = {}
    for target in public:
        old = target["position"]
        legacy_entities[target_ids[target["ref"]]] = {
            "position": {"lon": old["x"], "lat": old["y"], "alt": old["z"]},
            "health": target["initial_health"],
            "type": target["type"],
        }
    compiled = {
        "plan": plan,
        "unit_ids": unit_ids,
        "target_ids": target_ids,
        "candidate_id": choice,
        "legacy_initial_observation": {"entities": legacy_entities},
        "frontier_plan": frontier_plan,
        "l_frontier_compression": l_frontier_compression,
    }
    if os.environ.get("CZ_L_SEARCH_V1_ACTIVE", "0") == "1":
        compiled["l_search_v1_route_override"] = install_search_route_override(
            plan, unit_ids, adapter
        )
    else:
        compiled["l_search_v1_route_override"] = {
            "active": False,
            "scope": "L initial search waypoints only",
        }
    deployment = {
        unit_ids[unit["unit_key"]]: tuple(
            round(value, 6) for value in adapter.to_new_point(unit["deployment"][:2])
        )
        for unit in plan["units"]
    }
    original_units = copy.deepcopy(compiled['plan']['units'])
    from .j13_selector import propose, apply, SELECTED
    groups, _ = propose(compiled["plan"], observation, adapter)
    if groups[SELECTED]:
        apply(compiled, deployment, adapter, groups[SELECTED])
    from . import j15_quota
    compiled["j15_late"] = j15_quota.eligible(compiled, original_units)
    proposed = j15_quota.propose(compiled, original_units, case, adapter, ["lateFour"])
    j15_quota.apply(compiled, deployment, adapter, proposed["lateFour"])
    if any(u["role"]=="L" for u in proposed["lateFour"].values()):
        from . import j16_selector
        changes = j16_selector.propose(compiled, original_units, case, adapter, ["A08_M"])
        j16_selector.apply(compiled, deployment, adapter, changes["A08_M"])
    from . import j17_selector, j17_backed
    if j17_backed.eligible(compiled):
        tasks = j17_backed.propose(compiled, original_units, case, adapter, ["mother"])
        j17_backed.apply(compiled, deployment, adapter, tasks["mother"])
    elif compiled.get("j15_late") or any(u["role"] == "L" for u in proposed["lateFour"].values()):
        tasks = j17_selector.propose(compiled, case, observation, ["joint"], adapter)
        j17_selector.apply(compiled, deployment, adapter, tasks["joint"])
        if tasks["joint"][0] and tasks["joint"][1] is None:
            from . import j18_selector
            team = j18_selector.propose(compiled, original_units, case, adapter, ["A09_lead"])
            j18_selector.apply(compiled, deployment, adapter, team["A09_lead"])
            if team["A09_lead"]:
                from . import j19_balance
                swaps = j19_balance.propose(compiled, original_units, case, adapter, ["nearfull_shared_3_base"])
                j19_balance.apply(compiled, deployment, adapter, swaps["nearfull_shared_3_base"])
                if swaps["nearfull_shared_3_base"]:
                    from . import j20_path
                    roster = j20_path.propose(compiled, original_units, case, adapter, ['spread0_cross'])
                    j20_path.apply(compiled, deployment, adapter, roster['spread0_cross'])
                    if roster['spread0_cross']:
                        from . import j21_window
                        starts = j21_window.propose(compiled, ['20_keep'])
                        j21_window.apply(compiled, starts['20_keep'])
                        from . import j22_stage
                        options = j22_stage.propose(compiled, ['pair_full'])
                        j22_stage.apply(compiled, options['pair_full'])
                        from . import j23_sky
                        choices = j23_sky.propose(compiled, ['bridge_trio'])
                        j23_sky.apply(compiled, choices['bridge_trio'])

    from . import j20_front
    if j20_front.eligible(compiled):
        forward = j20_front.propose(compiled, original_units, case, adapter, ['near_HM_hold'])
        j20_front.apply(compiled, deployment, adapter, forward['near_HM_hold'])
    if compiled.get("j17_config"):
        from . import j23_near
        expanded = j23_near.propose(compiled, ['follow_pair_keep'])
        j23_near.apply(compiled, expanded['follow_pair_keep'])
    from . import j24_transfer
    rule24 = {'late': 'old_pair_keep'}.get(j24_transfer.scope(compiled))
    if rule24:
        config24 = j24_transfer.propose(compiled, [rule24])[rule24]
        j24_transfer.apply(compiled, config24)
    if compiled.get("j23_sky"):
        from . import j25_roles
        config25 = j25_roles.propose(compiled, ['low_opposite'], adapter)['low_opposite']
        j25_roles.apply(compiled, config25, adapter, case, deployment)
    if compiled.get("j24_transfer"):
        from . import j26_edge
        config26 = j26_edge.propose(compiled, ['low_inside'], adapter)['low_inside']
        j26_edge.apply(compiled, config26, adapter, case, deployment)
    if compiled.get("j25_roles") or (True and compiled.get("j23_near")):
        from . import j27_relay
        config27 = j27_relay.propose(compiled, ['last_team'], adapter)['last_team']
        j27_relay.apply(compiled, config27, adapter, case, deployment)
    from . import j28_scout
    rule28 = {'long': 'outer_keep', 'late': 'outer_keep'}.get(j28_scout.domain(compiled))
    if rule28:
        config28 = j28_scout.propose(compiled, [rule28], adapter, case)[rule28]
        j28_scout.apply(compiled, config28, adapter, case, deployment)

    from . import j31_horizon, j31_routes
    rule31 = j31_routes.route(compiled, j31_horizon, {'depth': 'old_offset', 'short': 'second_keep', 'thin': 'joint_keep'})
    if rule31:
        cfg31 = j31_horizon.propose(compiled, [rule31], adapter, observation)[rule31]
        j31_horizon.apply(compiled, cfg31, adapter, deployment)
    from . import j32_pass
    j32_pass.deploy(compiled, adapter, observation, deployment)
    from . import j33_relief
    j33_relief.deploy(compiled, adapter, observation, deployment)
    from . import j34_range
    j34_range.deploy(compiled, adapter, observation, deployment)
    from . import j35_wind
    j35_wind.deploy(compiled, adapter, observation, deployment)
    from . import j36_span
    j36_span.deploy(compiled, adapter, observation, deployment)
    from . import j37_wave0
    j37_wave0.deploy(compiled, adapter, observation, deployment)
    from . import j38_wave0
    j38_wave0.deploy(compiled, adapter, observation, deployment)
    from . import j39_wave0
    j39_wave0.deploy(compiled, adapter, observation, deployment)
    from . import j40_wave0
    j40_wave0.deploy(compiled, adapter, observation, deployment)
    from . import j41_wave0
    j41_wave0.deploy(compiled, adapter, observation, deployment)
    return compiled, deployment, polygon


class Deployment(BaseDeployment):
    def deploy(self, observation):
        global _STATE
        if _STATE is not None:
            raise RuntimeError("CZ deployment state already exists")
        map_name = os.environ.get("CZ_MAP")
        if map_name not in CHOICES:
            raise ValueError("CZ_MAP must identify one frozen launch20 map")
        seed = observation.get("seed")
        if type(seed) is not int or not 0 <= seed <= 2 ** 32 - 1:
            raise ValueError(f"Evaluation seed must be a uint32 integer, got {seed!r}")
        adapter = CoordinateAdapter(map_name)
        compiled, deployment, polygon = _compile_from_deployment(observation, map_name, adapter)
        _STATE = EpisodeState(map_name, seed, adapter, compiled, polygon)
        return deployment


class RedAttack(BaseAgent):
    shares_read_only_communications = True

    def __init__(self, entity_id, init_observation):
        history_length = 0 if _STATE is not None and _STATE.compact_observations else 1
        super().__init__(entity_id, init_observation, history_length=history_length)
        if _STATE is None:
            raise RuntimeError("CZ Deployment must run before RedAttack construction")
        self.state = _STATE
        self.legacy_observation = None
        self.group = None
        self.task = {}
        self.launch_step = -1
        self.set_acc_z_z = 0
        self._closed = False
        self.state.configure_agent(self)

    def get_obs(self, observation):
        super().get_obs(observation)
        self.state.l_search_shadow.record(observation, self.task)
        self.legacy_observation = self.state.observation(observation)
        self.public_observation = observation
        if ((self.state.ultra_flight.enabled or self.state.frontier_enabled)
                and int(observation['self']['type']) == 21002):
            # All units launch at step 0 in the official deployment contract.
            speed = math.dist(vector(observation['self'].get('vel')), (0, 0, 0))
            if self.state.frontier_enabled:
                unit_key = self.state.key_by_id[self.entity_id]
                budget = l_frontier_budget(
                    observation['step'], vector(observation['self']['pos']),
                    self.state.frontier_deployment_by_key[unit_key], self.state.map_tier,
                )
            else:
                budget = l_budget(observation['step'], speed)
            self.legacy_observation['ultra_flight_budget'] = budget
            self.legacy_observation['ultra_public_position_m'] = vector(observation['self']['pos'])
            if int(observation['step']) % 25 == 0:
                self.state.ultra_flight.record(os.environ.get('CZ_OUTPUT_DIR'), dict(
                    role='L', step=int(observation['step']), entity_id=self.entity_id,
                    public_position_m=vector(observation['self']['pos']),
                    public_velocity_mps=vector(observation['self'].get('vel')),
                    task_kind=self.task.get('kind'), target_id=self.task.get('target_id'),
                    budget=budget,
                ))
        self.task.update(self.state.receipts.get(self.entity_id, {}))
        self.group = self.state.receive(self.entity_id, self.legacy_observation, self.task)

    def get_action(self):
        if self.legacy_observation is None or self.group is None:
            raise RuntimeError("The environment must provide an isolated observation")
        from .j12_selector import dispatch
        return dispatch(EpisodeState.decide, self.state, self)

    def on_feedback(self, observation, action, reward, info):
        if self.state.compact_observations:
            self.public_observation = self.latest_observation = self.legacy_observation = None
            self.group = None

    def on_reset(self):
        # The official runner calls reset immediately after construction.  This
        # is a single-episode frozen evaluation, so no shared policy reset occurs.
        self.legacy_observation = None
        self.group = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.state.close_agent()
