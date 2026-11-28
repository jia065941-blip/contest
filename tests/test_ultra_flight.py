import math
import unittest
from user_agents.cz_ppo.ultra_flight import UltraFlight, l_budget
from user_agents.cz_ppo.l_search.lifecycle import LSearchLifecycle
from user_agents.cz_ppo.compat import CoordinateAdapter


def observation(step=300, stage=3, tracks=None):
    return dict(step=step, entity_id=123, self=dict(type=21000, stage=stage,
        pos=dict(x=0, y=0, z=3000), vel=dict(x=200, y=0, z=0),
        detectInfo=tracks or {}))


class FlightTests(unittest.TestCase):
    def test_budget_is_not_lifetime(self):
        powered, coast, slow = l_budget(600, 100), l_budget(800, 83), l_budget(1100, 31)
        self.assertGreater(powered['remaining_range_m'], coast['remaining_range_m'])
        self.assertGreater(coast['scheduling_budget_s'], slow['scheduling_budget_s'])
        self.assertEqual(slow['scheduling_budget_s'], 0)
        self.assertEqual(slow['physical_lifetime_remaining_s'], 700)
        self.assertGreater(l_budget(1164, 60)['scheduling_budget_s'], 0)

    def test_l_release_uses_public_metres(self):
        adapter = CoordinateAdapter('H07')
        skill = LSearchLifecycle(adapter, enabled=True)
        def no_conversion(*args):
            raise AssertionError('public position must not be reconverted')
        adapter.to_new_point = no_conversion
        report = dict(position=[11, 2, 2000], public_position_m=[0, 0, 2000],
                      task=dict(kind='search'), remaining_life_s=190,
                      ultra_flight_budget=l_budget(700, 100))
        self.assertEqual(skill.observe(700, {'L001': report}), frozenset({'L001'}))
        self.assertEqual(skill.events[0].reason, 'flight_range_reserve')

    def test_old_l_lifecycle_unchanged_without_budget(self):
        adapter = CoordinateAdapter('H07')
        skill = LSearchLifecycle(adapter, enabled=True)
        report = dict(position=adapter.to_old_point([0, 0, 2000]), task=dict(kind='search'))
        self.assertFalse(skill.observe(700, {'L001': report}))

    def test_h_no_threat_releases_persistent_manoeuvre(self):
        skill = UltraFlight(True)
        emitted, audit = skill.h_motion(observation(), [4400, 0], -1)
        self.assertEqual(emitted, 0)
        self.assertEqual(audit['reason'], 'terminal_no_imminent_threat')

    def test_h_cruise_keeps_ppo(self):
        emitted, _ = UltraFlight(True).h_motion(observation(stage=2), [20000, 0], 1)
        self.assertEqual(emitted, 1)

    def test_h_imminent_threat_has_bounded_burst_and_recovery(self):
        skill = UltraFlight(True)
        track = dict(entity_type=24000, pos=dict(x=1000, y=0, z=3000),
                     vel=dict(x=-200, y=0, z=0))
        emitted = [skill.h_motion(observation(step=s, tracks={5: track}), [4400, 0], -1)[0]
                   for s in range(300, 309)]
        self.assertEqual(emitted, [-1]*6+[0, 0, -1])

    def test_h_cpa_detects_fast_approach(self):
        track = dict(entity_type=24000, pos=dict(x=6000, y=0, z=3000),
                     vel=dict(x=-500, y=0, z=0))
        emitted, audit = UltraFlight(True).h_motion(observation(tracks={5: track}), [4400, 0], 1)
        self.assertEqual(emitted, 1)
        self.assertTrue(audit['imminent_threat'])

    def test_lead_is_bounded_legal_coordinate_only(self):
        track = dict(entity_type=9400, pos=dict(x=9900, y=0, z=0),
                     vel=dict(x=30, y=0, z=0), detected_step=299)
        bound = lambda p: [min(10000, max(-10000, p[0])), min(10000, max(-10000, p[1]))]
        skill = UltraFlight(True)
        point, audit = skill.predict_goal(observation(tracks={5: track}), 5, [9900, 0], bound)
        self.assertEqual(point, [10000, 0])
        self.assertGreater(audit['clipped_distance_m'], 0)
        track['detected_step'] = 290
        self.assertEqual(skill.predict_goal(observation(tracks={5: track}), 5, [9900, 0], bound)[0], [9900, 0])

    def test_hidden_or_unknown_target_never_predicted(self):
        point, audit = UltraFlight(True).predict_goal(observation(), 5, [4000, 0], lambda p: p)
        self.assertEqual(point, [4000, 0])
        self.assertEqual(audit['prediction'], 'no_local_track')
