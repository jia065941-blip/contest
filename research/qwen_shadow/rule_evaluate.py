"""Run a frozen release map with experimental rule-controlled motion."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "releases" / "merged_hp_seed2_20261101"
FORMAL_ENTRY = RELEASE / "app" / "native_entry.py"
RULE_ENTRY = Path(__file__).with_name("rule_native_entry.py")


def _argument(name: str) -> Path:
    try:
        return Path(sys.argv[sys.argv.index(name) + 1]).resolve()
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"{name} is required") from exc


out = _argument("--out")
trace_root = out / "rule_override_inputs"
sys.path.insert(0, str(RELEASE))
spec = importlib.util.spec_from_file_location(
    "frozen_release_evaluate_rule_diagnostic", RELEASE / "evaluate.py"
)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

original_popen = subprocess.Popen


def rule_popen(command, *args, **kwargs):
    command = list(command)
    if str(FORMAL_ENTRY) in command:
        command[command.index(str(FORMAL_ENTRY))] = str(RULE_ENTRY)
        environment = dict(kwargs.get("env") or os.environ)
        scenario = command[command.index("--scenario") + 1]
        map_name = Path(scenario).name
        environment["QWEN_RULE_OVERRIDE_DIR"] = str(trace_root / map_name)
        kwargs["env"] = environment
    return original_popen(command, *args, **kwargs)


module.subprocess.Popen = rule_popen
module.main()
if "--prepare-only" in sys.argv:
    raise SystemExit(0)

rows = []
for path in sorted(trace_root.rglob("trace-*.jsonl")):
    with path.open(encoding="utf-8") as stream:
        rows.extend(json.loads(line) for line in stream if line.strip())
counts = Counter(int(row["executed_action"]) for row in rows)
fallbacks = sum(bool(row["mask_fallback"]) for row in rows)
hashes = sorted({row["knowledge_sha256"] for row in rows})
manifest = {
    "schema_version": "native-rule-override-report-v1",
    "status": "complete" if rows and len(hashes) == 1 else "failed",
    "experimental": True,
    "formal_release_claim_invalidated": True,
    "reason": "V12-R3 select_action was intentionally replaced by executable knowledge rules",
    "rows": len(rows),
    "executed_action_counts": {str(action): counts[action] for action in range(3)},
    "mask_fallbacks": fallbacks,
    "knowledge_sha256": hashes[0] if len(hashes) == 1 else hashes,
    "trace_root": str(trace_root),
    "scope": "single-map diagnostic; not deployment or generalization evidence",
}
(out / "rule_override_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
summary_path = out / "summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
summary["experimental_rule_override"] = manifest
summary["limitation"] = (
    "Experimental knowledge-rule motion override. Frozen release validation fields "
    "do not certify the replaced low-level policy; use only as a diagnostic."
)
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False))

