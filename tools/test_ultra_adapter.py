"""Run preserved CZ/L regression tests, including function-style tests."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
suite = unittest.TestSuite()
for path in sorted((ROOT/'tests').glob('test_*.py')):
    if not (path.name.startswith('test_l_') or path.name in (
            'test_cz_ppo_adapter.py', 'test_ultra_flight.py', 'test_frontier_plan.py')):
        continue
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    for name, function in inspect.getmembers(module, inspect.isfunction):
        if name.startswith('test_'):
            assert not inspect.signature(function).parameters, name
            suite.addTest(unittest.FunctionTestCase(function))
output = ROOT/'results/migration'
output.mkdir(parents=True, exist_ok=True)
with (output/'adapter_tests.log').open('w') as stream:
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
status = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
              status='passed' if result.wasSuccessful() else 'failed')
(output/'adapter_tests.json').write_text(json.dumps(status, indent=2)+'\n')
print(json.dumps(status))
raise SystemExit(not result.wasSuccessful())
