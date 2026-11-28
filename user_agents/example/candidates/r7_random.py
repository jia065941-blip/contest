from user_agents.example.spatial.runtime import SpatialAttack, SpatialDeployment


class Deployment(SpatialDeployment):
    variant = 'recovery'
    allocation_policy = 'random'


class RedAttack(SpatialAttack):
    variant = 'recovery'
    renew_satellite = True
