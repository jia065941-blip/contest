"""Component-local and no-death-inference tests for dark-track ACK state."""

import unittest

from user_agents.cz_ppo.l_search.track_registry import (
    DarkTrackRegistry,
    LegalDarkTrack,
    LTrackReport,
)


class DarkTrackRegistryTest(unittest.TestCase):
    def test_track_does_not_cross_separated_components(self):
        registry = DarkTrackRegistry()
        track = LegalDarkTrack(91, (1.0, 2.0, 0.0), 0, 1)
        registry.step(0, (
            LTrackReport(1, "a", (track,)),
            LTrackReport(2, "b", ()),
        ))
        self.assertEqual(registry.acknowledged_units("a", 91), (1,))
        self.assertEqual(registry.acknowledged_units("b", 91), ())

    def test_reunion_merges_only_member_held_records(self):
        registry = DarkTrackRegistry()
        track = LegalDarkTrack(91, (1.0, 2.0, 0.0), 0, 1)
        registry.step(0, (
            LTrackReport(1, "a", (track,)),
            LTrackReport(2, "b", ()),
        ))
        registry.step(1, (
            LTrackReport(1, "joined", (track,)),
            LTrackReport(2, "joined", (track,)),
        ))
        self.assertEqual(registry.acknowledged_units("joined", 91), (1, 2))

    def test_missing_refresh_increases_age_but_never_deletes_track(self):
        registry = DarkTrackRegistry()
        track = LegalDarkTrack(91, (1.0, 2.0, 0.0), 0, 1)
        registry.step(0, (LTrackReport(1, "a", (track,)),))
        registry.step(1, (LTrackReport(1, "a", ()),))
        self.assertEqual(registry.acknowledged_units("a", 91), (1,))
        self.assertEqual(registry.freshest_age("a", 91), 1)

    def test_future_track_is_rejected(self):
        registry = DarkTrackRegistry()
        with self.assertRaises(ValueError):
            registry.step(0, (
                LTrackReport(1, "a", (LegalDarkTrack(91, (0, 0, 0), 1, 1),)),
            ))


if __name__ == "__main__":
    unittest.main()
