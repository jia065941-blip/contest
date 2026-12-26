"""V2F with the already selected opening replayed from an identical legal request."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPENINGS = HERE / "opening"


def load_opening():
    spec = importlib.util.spec_from_file_location("rsi_active_opening", OPENINGS / "policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


opening = load_opening()
RedAttack = opening.RedAttack
spec = importlib.util.spec_from_file_location("frozen_selector", OPENINGS / "selector.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


class ReplayClient:
    def __init__(self):
        self.model = selector.read(OPENINGS / "active_experience.json")["model"]
        self.request_sha256 = None

    def call(self, system, payload, _folder, max_tokens):
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": canonical}],
            "response_format": {"type": "json_object"}, "max_tokens": max_tokens,
            "thinking": {"type": "enabled"}, "reasoning_effort": "high",
        }
        serialized = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.request_sha256 = hashlib.sha256(serialized.encode()).hexdigest()
        cache = selector.read(OPENINGS / "answers.json")
        if self.request_sha256 not in cache:
            raise ValueError("Unknown opening request; no fallback")
        return cache[self.request_sha256]


class Deployment(opening.Deployment):
    def deploy(self, observation):
        client = ReplayClient()
        choice = selector.choose(observation, client=client)["choice"]
        os.environ["CZ_CANDIDATE"] = choice
        try:
            plan = super().deploy(observation)
        finally:
            os.environ.pop("CZ_CANDIDATE", None)
        path = Path(os.environ["CZ_RSI_CASE"]) / "opening.json"
        path.write_text(json.dumps({"choice": choice, "request_sha256": client.request_sha256}) + "\n")
        return plan
