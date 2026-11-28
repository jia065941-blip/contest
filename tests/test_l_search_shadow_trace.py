"""Tests for the no-feedback L shadow recorder and offline audit."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from tools.audit_l_search_shadow import audit, communication_components, load_trace
from user_agents.cz_ppo.l_search.shadow_trace import LSearchShadowRecorder


class LSearchShadowTraceTest(unittest.TestCase):
    def test_recorder_keeps_only_l_legal_observation(self):
        recorder = LSearchShadowRecorder(True)
        recorder.record({
            "step": 3,
            "entity_id": 11,
            "self": {
                "type": 21002,
                "pos": {"x": 1.0, "y": 2.0, "z": 2000.0},
                "health": 1.0,
                "isVisible": True,
                "commRangeInfo": {12: {}},
                "detectInfo": {
                    91: {
                        "entity_id": 91,
                        "entity_type": 9500,
                        "pos": {"x": 9.0, "y": 8.0, "z": 0.0},
                        "detected_step": 3,
                        "detect_from": 11,
                    },
                    92: {"entity_id": 92, "entity_type": 24000},
                },
            },
        })
        self.assertEqual(len(recorder.rows), 1)
        self.assertEqual(recorder.rows[0]["peer_ids"], [12])
        self.assertEqual([row["target_id"] for row in recorder.rows[0]["legal_dark_tracks"]], [91])

    def test_trace_round_trip_marks_no_feedback(self):
        recorder = LSearchShadowRecorder(True)
        recorder.rows.append({
            "step": 0,
            "unit_id": 11,
            "position": [0.0, 0.0, 2000.0],
            "active": True,
            "peer_ids": [],
            "legal_dark_tracks": [],
        })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl.gz"
            recorder.write(path, map_name="E01", seed=2, map_bounds=(0, 20_000, 0, 12_000))
            metadata, rows = load_trace(path)
            self.assertFalse(metadata["fed_back_to_policy"])
            self.assertEqual(rows, recorder.rows)
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                self.assertEqual(json.loads(next(stream))["format"], "l-search-shadow-v1")

    def test_component_graph_is_deterministic(self):
        rows = [
            {"unit_id": 1, "active": True, "peer_ids": [2]},
            {"unit_id": 2, "active": True, "peer_ids": []},
            {"unit_id": 3, "active": True, "peer_ids": []},
        ]
        self.assertEqual(
            communication_components(rows),
            {1: (1, 2), 2: (1, 2), 3: (3,)},
        )

    def test_synthetic_audit_completes(self):
        metadata = {
            "format": "l-search-shadow-v1",
            "map": "E01",
            "seed": 2,
            "map_bounds": [0, 20_000, 0, 12_000],
            "input_scope": "isolated L public observation only",
            "fed_back_to_policy": False,
        }
        rows = []
        for step in range(3):
            rows.extend([
                {
                    "step": step,
                    "unit_id": 1,
                    "position": [1000.0 + step * 500.0, 1000.0, 2000.0],
                    "active": True,
                    "peer_ids": [2],
                    "legal_dark_tracks": [],
                },
                {
                    "step": step,
                    "unit_id": 2,
                    "position": [1000.0 + step * 500.0, 11_000.0, 2000.0],
                    "active": True,
                    "peer_ids": [1],
                    "legal_dark_tracks": [],
                },
            ])
        result = audit(metadata, rows)
        self.assertEqual(result["status"], "complete")
        self.assertGreater(result["actual_coverage"]["coverage_fraction"], 0.0)
        self.assertEqual(result["communications"]["max_component_count"], 1)


if __name__ == "__main__":
    unittest.main()
