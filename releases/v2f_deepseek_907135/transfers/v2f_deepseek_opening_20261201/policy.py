"""V2F SDK entry point using the active DeepSeek Markdown opening experience."""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


opening = load_local('v2f_opening_library', HERE.parent / 'v2f_opening_matched_20261201/policy.py')
selector = load_local('v2f_opening_deepseek_selector', HERE / 'selector.py')


class Deployment(opening.Deployment):
    def deploy(self, observation):
        output = os.environ.get('CZ_OUTPUT_DIR')
        audit = Path(output) / 'deepseek_opening' if output else None
        result = selector.choose(observation, audit_dir=audit)
        previous = os.environ.get('CZ_CANDIDATE')
        os.environ['CZ_CANDIDATE'] = result['choice']
        try:
            return super().deploy(observation)
        finally:
            if previous is None:
                os.environ.pop('CZ_CANDIDATE', None)
            else:
                os.environ['CZ_CANDIDATE'] = previous


RedAttack = opening.RedAttack
__all__ = ['Deployment', 'RedAttack']
