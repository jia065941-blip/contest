"""J12 candidate: a frozen choice between the project's existing game modules."""
from collections import Counter


def selected_keys(plan):
    h = [u for u in plan["units"] if u["role"] == "H"]
    counts = Counter(u["task"].get("target_ref") for u in h)
    hives = {t["ref"] for t in plan["public_targets"] if t["type"] == 9400}
    return {u["unit_key"] for u in h if u["task"].get("target_ref") in hives
            and counts[u["task"]["target_ref"]] < 3}


def configure(state):
    state.j12_selected = {state.id_by_key[k] for k in selected_keys(state.plan)}
    state.ultra_flight.enabled = False


def dispatch(native, state, agent):
    previous = state.ultra_flight.enabled
    try:
        if int(agent.legacy_observation["self"]["type"]) == 21000:
            state.ultra_flight.enabled = agent.entity_id in state.j12_selected
        return native(state, agent)
    finally:
        state.ultra_flight.enabled = previous
