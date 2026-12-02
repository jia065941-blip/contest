"""Run the frozen native entry with an experimental local rule motion policy."""

from __future__ import annotations

import builtins
from pathlib import Path
import runpy
import sys


REPO = Path(__file__).resolve().parents[2]
APP = REPO / "releases" / "merged_hp_seed2_20261101" / "app"
sys.path.insert(0, str(REPO))

original_import = builtins.__import__


def importing(name, globals=None, locals=None, fromlist=(), level=0):
    module = original_import(name, globals, locals, fromlist, level)
    if name == "agents":
        base_agents = sys.modules.get("base_agents")
        if base_agents is None:
            raise RuntimeError("agents loaded without base_agents")
        from research.qwen_shadow.rule_override import install

        install(base_agents)
        builtins.__import__ = original_import
    return module


builtins.__import__ = importing
try:
    runpy.run_path(str(APP / "native_entry.py"), run_name="__main__")
finally:
    builtins.__import__ = original_import

