from user_agents.example.spatial.runtime import SpatialAttack, SpatialDeployment


class Deployment(SpatialDeployment):
    variant = 'recovery'
    allocation_policy = 'priority'
    arrival_policy = 'earliest'


class RedAttack(SpatialAttack):
    variant = 'recovery'
    renew_satellite = True
