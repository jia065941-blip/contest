"""Use fixed original-ID A00–A23 openings with the published V2F overlays."""
import importlib.util
import os
from pathlib import Path

from user_agents.cz_ppo import policy as frozen

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'v2f_fixed_opening_bridge', HERE.parent / 'pku_newopenings_oldfull_seed1_20261122/compile_public.py')
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
SETUP = None
SOURCE = None


class FixedOpening:
    """Supply the predeclared plan ID without loading historical API responses."""
    evidence = {'mode': 'fixed authorized opening; no API calls'}


def fixed_choice(observation, *, client, audit_dir):
    return {'choice': SOURCE}


bridge.FrozenActualClient = FixedOpening
bridge.choose = fixed_choice


class Deployment(frozen.Deployment):
    def deploy(self, observation):
        global SETUP, SOURCE
        name = os.environ['CZ_MAP']
        choice = os.environ['CZ_CANDIDATE']
        if choice == 'default':
            return super().deploy(observation)
        index = int(choice[1:])
        if not 0 <= index < 24 or choice != f'A{index:02d}':
            raise ValueError(f'Unknown opening {choice}')
        if index < 12:
            frozen.CHOICES[name] = choice
            return super().deploy(observation)

        SOURCE = f'A{index - 12:02d}'
        adapter = frozen.CoordinateAdapter(name)
        compiled, deployment, polygon = bridge._compile_from_deployment(observation, adapter)
        compiled['plan'], compression = frozen.apply_l_frontier_compression(
            compiled['plan'], observation, adapter,
            enabled=os.environ.get('CZ_L_PHASE_V2E') == '1',
            maximum_depth_m=10_000.0,
        )
        compiled.update(
            candidate_id=choice, l_frontier_compression=compression,
            l_search_v1_route_override={'active': False, 'scope': 'L initial search waypoints only'},
        )
        if compression['enabled']:
            for unit in compiled['plan']['units']:
                if unit['role'] == 'L':
                    xy = adapter.to_new_point(unit['deployment'][:2])
                    deployment[compiled['unit_ids'][unit['unit_key']]] = tuple(round(value, 6) for value in xy)
        frozen.CHOICES[name] = choice
        SETUP = (name, observation['seed'], adapter, compiled, polygon)
        return deployment


class RedAttack(frozen.RedAttack):
    def __init__(self, entity_id, init_observation):
        if frozen._STATE is None:
            name, seed, adapter, compiled, polygon = SETUP
            finalized = bridge.finalize(compiled, init_observation['map_area'], adapter)
            # Finalization computes waypoints in the legal map bounds. The
            # group plan must retain the deployment already applied above.
            positions = {u['unit_key']: u['deployment'] for u in compiled['plan']['units']}
            for unit in finalized['plan']['units']:
                unit['deployment'] = positions[unit['unit_key']]
            frozen._STATE = frozen.EpisodeState(name, seed, adapter, finalized, polygon)
        super().__init__(entity_id, init_observation)
