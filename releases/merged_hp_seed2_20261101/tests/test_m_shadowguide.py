import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m_shadow", ROOT/"app/skills/m_shadowguide/runtime.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def ctx(step, *, satellite=False, relay=False, position=(120.0, 30.0, 3000.0), track=None, ms=1):
    return dict(role="M", binding_matches=True, step=step, time_s=step,unit_id=7,
                position=list(position), target_id=7, own_track=track,
                satellite_active=satellite, relay_verified=relay,
                same_target_m_count=ms, nearest_interceptor_m=None,
                peer_h=[],peer_m=[],sentry_tracks={},
                map_bounds=[119.0, 122.0, 29.0, 32.0])


class TestMShadow(unittest.TestCase):
    def test_a_is_identity(self):
        d, mem = m.step(ctx(10), {}, "a_current")
        self.assertIsNone(d["waypoint"]); self.assertFalse(d["clear_maneuver"]); self.assertEqual(mem, {})

    def test_satellite_history_projects_without_changing_target(self):
        mem = {}
        for step, lon in ((10, 120.0), (15, 120.00055)):
            d, mem = m.step(ctx(step, satellite=True,
                                track={"position":[lon,30.0,0.0],"timestamp_s":step}), mem, "b_sat_cache")
            self.assertIsNone(d["waypoint"])
        d, mem = m.step(ctx(20), mem, "b_sat_cache")
        self.assertIsNotNone(d["waypoint"]); self.assertEqual(d["target_id"], 7)
        self.assertGreater(d["waypoint"][0], 120.00055)

    def test_relay_has_priority(self):
        mem = {}
        for step, lon in ((10, 120.0), (15, 120.00055)):
            _, mem = m.step(ctx(step, satellite=True,
                                track={"position":[lon,30.0,0.0],"timestamp_s":step}), mem, "c_h_relay")
        for step, lon in ((20, 120.0011), (25, 120.00165)):
            _, mem = m.step(ctx(step, relay=True,
                                track={"position":[lon,30.0,0.0],"timestamp_s":step}), mem, "c_h_relay")
        d, _ = m.step(ctx(28), mem, "c_h_relay")
        self.assertEqual(d["source"], "same_target_H_memory")

    def test_terminal_clear_is_threat_gated(self):
        mem = {}
        for step, lon in ((10, 120.0), (15, 120.00055)):
            _, mem = m.step(ctx(step, satellite=True,
                                track={"position":[lon,30.0,0.0],"timestamp_s":step}), mem, "d_terminal")
        d, _ = m.step(ctx(20, position=(120.0,30.0,3000.0)), mem, "d_terminal")
        self.assertEqual(d["state"], "TERMINAL_COMMIT"); self.assertTrue(d["clear_maneuver"])
        threatened = ctx(20, position=(120.0,30.0,3000.0)); threatened["nearest_interceptor_m"] = 3000.0
        d, _ = m.step(threatened, mem, "d_terminal")
        self.assertFalse(d["clear_maneuver"])

    def test_e_requires_real_package_for_extra_frequency(self):
        mem = {}
        for step, lon in ((10, 120.0), (15, 120.00055)):
            _, mem = m.step(ctx(step, satellite=True, ms=2,
                                track={"position":[lon,30.0,0.0],"timestamp_s":step}), mem, "e_packaging")
        d, _ = m.step(ctx(17, position=(119.7,30.0,3000.0), ms=2), mem, "e_packaging")
        self.assertIsNone(d["waypoint"])
        d, _ = m.step(ctx(18, position=(119.7,30.0,3000.0), ms=2), mem, "e_packaging")
        self.assertIsNotNone(d["waypoint"])

    def test_e_never_retargets_after_peer_h_disappears(self):
        first=ctx(100);first["peer_h"]=[{"id":1,"target_id":99,"position":[120.0,30.0,3000.0],
            "distance_to_target_m":10000.0}]
        _,mem=m.step(first,{},"e_packaging")
        later=ctx(110);later["sentry_tracks"]={"99":{"position":[120.1,30.0,0.0],"timestamp_s":110}}
        d,_=m.step(later,mem,"e_packaging")
        self.assertIsNone(d["target_override"])
        self.assertEqual(d["target_id"],7)

if __name__ == "__main__": unittest.main()
