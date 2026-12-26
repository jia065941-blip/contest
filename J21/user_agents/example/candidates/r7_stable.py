from user_agents.example.spatial.runtime import SpatialAttack, SpatialDeployment


class Deployment(SpatialDeployment):
    variant = 'recovery'
    allocation_policy = 'priority'
    stable_strike_tasks = True


class RedAttack(SpatialAttack):
    variant = 'recovery'
    renew_satellite = True
