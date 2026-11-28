"""Policy-side flight budgets and guidance; public Cartesian metres only.

The coast model is a conservative scheduling estimate, NOT an engine lifetime
or a guarantee of reachability. No native model, hidden angle or truth is read.
"""
from collections import Counter
import gzip
import json
import math
from pathlib import Path


def vector(value):
    return tuple(float((value or {}).get(axis, 0.0)) for axis in ('x', 'y', 'z'))


def l_budget(age, speed):
    # Official thrust=700 s and outer lifetime=1800 s. The scheduling priors
    # (0.22 m/s² coasting, 35 m/s reserve floor) are deliberately separate.
    age = max(0.0, float(age))
    speed = min(100.0, max(0.0, float(speed)))
    powered = min(max(0.0, 700.0-age), max(0.0, 1800.0-age))
    coast_speed = 100.0 if powered else speed
    coast_time = min(max(0.0, 1800.0-age-powered),
                     max(0.0, (coast_speed-35.0)/0.22))
    distance = powered*100.0 + coast_speed*coast_time - 0.11*coast_time**2
    # Existing schedulers price distance at 100 m/s. Supply an explicitly
    # distance-equivalent budget, never label it physical remaining lifetime.
    return dict(age_s=age, speed_mps=speed, remaining_range_m=distance,
                scheduling_budget_s=max(0, int(distance/100.0)-30),
                physical_lifetime_remaining_s=max(0.0, 1800.0-age),
                strike_ready=distance <= 30000.0)


class UltraFlight:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.metrics = Counter()
        self.bursts = {}
        self.log = None

    def record(self, output, row):
        if not output:
            return
        if self.log is None:
            Path(output).mkdir(parents=True, exist_ok=True)
            self.log = gzip.open(Path(output)/'ultra_flight.jsonl.gz', 'wt')
        self.log.write(json.dumps(row, allow_nan=False)+'\n')

    def predict_goal(self, observation, target_id, goal, bound):
        """Only a legal coordinate action; never inject native target velocity."""
        own = observation['self']
        tracks = own.get('detectInfo') or {}
        track = tracks.get(target_id, tracks.get(str(target_id)))
        if not track or int(track.get('entity_type', -1)) not in (9400, 9600):
            return list(goal), {'prediction': 'no_local_track'}
        step = int(observation['step'])
        age = step-int(track.get('detected_step', -10000))
        if not 0 <= age <= 2 or 'pos' not in track or 'vel' not in track:
            return list(goal), {'prediction': 'stale_or_incomplete_track'}
        p, v = vector(track['pos']), vector(track['vel'])
        own_p = vector(own['pos'])
        speed = max(50.0, math.dist(vector(own.get('vel')), (0, 0, 0)))
        # A capped time-to-go lead of a legally observed moving target. Keep
        # the normal CZ goal for distant targets; no long extrapolated chase.
        distance = math.dist(own_p, p)
        if distance > 12000.0:
            return list(goal), {'prediction': 'outside_terminal_range'}
        horizon = age + min(10.0, distance/speed)
        proposed = [p[i] + horizon*v[i] for i in (0, 1)]
        point = bound(proposed)
        self.metrics['h_predict_steps'] += 1
        clipped = math.dist(point, proposed)
        self.metrics['h_predict_clipped'] += int(clipped > 1e-6)
        return point, dict(prediction='public_velocity_lead', horizon_s=horizon,
                           track_age_s=age, track_position_m=p,
                           track_velocity_mps=v, unclipped_goal_m=proposed,
                           clipped_distance_m=clipped)

    def h_motion(self, observation, goal, requested):
        own = observation['self']
        pos, vel = vector(own['pos']), vector(own.get('vel'))
        step, entity_id = int(observation['step']), int(observation['entity_id'])
        distance = math.dist(pos, (*goal[:2], 0.0))
        terminal = int(own.get('stage') or 0) >= 3 or distance <= 12000.0
        nearest = None
        imminent = False
        for track in (own.get('detectInfo') or {}).values():
            if int(track.get('entity_type', -1)) != 24000 or 'pos' not in track:
                continue
            age = step-int(track.get('detected_step', step))
            if age > 5:
                continue
            delta = tuple(a-b for a, b in zip(vector(track['pos']), pos))
            d = math.dist(delta, (0, 0, 0))
            nearest = d if nearest is None else min(nearest, d)
            relative = tuple(a-b for a, b in zip(vector(track.get('vel')), vel))
            vv = sum(v*v for v in relative)
            tca = -sum(a*b for a, b in zip(delta, relative))/vv if vv > 1e-9 else 0
            cpa = math.sqrt(sum((a+tca*b)**2 for a, b in zip(delta, relative)))
            imminent |= d <= 5000.0 or (0 < tca <= 10 and cpa < 500.0)
        burst, until = self.bursts.get(entity_id, (0, -1))
        actual, reason = float(requested), 'ppo'
        if terminal:
            if not imminent:
                actual, reason = 0.0, 'terminal_no_imminent_threat'
                burst = 0
            elif step < until:
                actual, reason = 0.0, 'terminal_guidance_recovery'
            elif requested and burst >= 6:
                actual, reason = 0.0, 'terminal_burst_limit'
                burst, until = 0, step+2
            else:
                burst = burst+1 if requested else 0
        else:
            burst, until = 0, -1
        self.bursts[entity_id] = (burst, until)
        self.metrics[reason] += 1
        self.metrics['h_motion_overrides'] += int(actual != requested)
        return actual, dict(reason=reason, requested=requested, emitted=actual,
                            distance_to_goal_m=distance, nearest_threat_m=nearest,
                            imminent_threat=imminent, terminal=terminal,
                            nonzero_burst_steps=burst)

    def close(self):
        if self.log:
            self.log.close()

    def audit(self):
        return dict(enabled=self.enabled, version='ultra_flight_v1',
                    inputs='public metres, velocity, stage and legal detections',
                    hidden_truth=False, native_parameters_changed=False,
                    l_thrust_s=700, l_outer_lifetime_s=1800,
                    l_coast_deceleration_prior_mps2=0.22, l_speed_reserve_mps=35,
                    l_release_range_m=30000, h_terminal_range_m=12000,
                    h_max_burst_steps=6, h_recovery_steps=2,
                    metrics=dict(self.metrics))
