"""Delegate to the frozen evaluator, replacing only its native executable path."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "releases" / "merged_hp_seed2_20261101"
FORMAL_ENTRY = RELEASE / "app" / "native_entry.py"
SHADOW_ENTRY = Path(__file__).with_name("shadow_native_entry.py")


def _argument(name: str) -> Path:
    try:
        return Path(sys.argv[sys.argv.index(name) + 1]).resolve()
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{name} is required") from exc


out = _argument("--out")
shadow_root = out / "qwen_shadow_inputs"
sys.path.insert(0, str(RELEASE))
spec = importlib.util.spec_from_file_location("frozen_release_evaluate", RELEASE / "evaluate.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

original_popen = subprocess.Popen


def shadow_popen(command, *args, **kwargs):
    command = list(command)
    if str(FORMAL_ENTRY) in command:
        command[command.index(str(FORMAL_ENTRY))] = str(SHADOW_ENTRY)
        environment = dict(kwargs.get("env") or os.environ)
        scenario = command[command.index("--scenario") + 1]
        map_name = Path(scenario).name
        environment["QWEN_SHADOW_DURABLE_DIR"] = str(shadow_root / map_name)
        kwargs["env"] = environment
    return original_popen(command, *args, **kwargs)


module.subprocess.Popen = shadow_popen
module.main()

