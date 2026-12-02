from collections import Counter
import math

import numpy as np

from user_agents.example.assignment.r1_priority import RedAttack as PriorityAttack
from user_agents.deployment import Deployment


class RedAttack(PriorityAttack):
    def __init__(self, entity_id, init_observation):
        super().__init__(entity_id, init_observation)
        self._accepted = None
        self._changed_at = -1000
        self.guidance_audit = Counter()

    def on_reset(self):
        super().on_reset()
        self._accepted = None
        self._changed_at = -1000
        self.guidance_audit.clear()

    def get_action(self):
        proposed = super().get_action()
        commander = self._execution._commander
        observation = self.latest_observation
        accepted_actions = []
        for row in proposed.tolist():
            if row[0] != 1:
                accepted_actions.append(row)
                continue
            target = commander.target_by_platform.get(self.entity_id)
            signature = (target, row[2], row[3])
            reason = self._rejection(signature, commander, observation)
            if reason is None:
                accepted_actions.append(row)
                if self._accepted is None or target != self._accepted[0]:
                    self._changed_at = observation['step']
                    self.guidance_audit['accepted_target_changes'] += 1
                self._accepted = signature
                continue
            self.guidance_audit[reason] += 1
            # 被拒绝的改派不能继续占用新目标的分配数；恢复本机实际执行任务。
            old = self._accepted[0]
            if target is not None:
                commander.assigned_by_target[target] = max(0, commander.assigned_by_target.get(target, 0) - 1)
            if old is None:
                commander.target_by_platform.pop(self.entity_id, None)
            else:
                commander.target_by_platform[self.entity_id] = old
                commander.assigned_by_target[old] = commander.assigned_by_target.get(old, 0) + 1
            commander.last_guidance[self.entity_id] = self._accepted
        return np.asarray(accepted_actions, dtype=np.float64).reshape(-1, 4)

    def _rejection(self, proposed, commander, observation):
        if self._accepted is None or proposed[0] == self._accepted[0]:
            return None
        own = observation['self']
        if own['stage'] != 2:
            return 'rejected_non_cruise'
        if observation['step'] - self._changed_at < 20:
            return 'rejected_cooldown'
        x, y = own['pos']['x'], own['pos']['y']
        dx, dy = proposed[1] - x, proposed[2] - y
        distance = math.hypot(dx, dy)
        vx, vy = own['vel']['x'], own['vel']['y']
        dot = dx * vx + dy * vy
        if distance < 5000 or dot <= 0 or 4 * dot * dot < distance * distance * (vx * vx + vy * vy):
            return 'rejected_distance_or_turn'
        old = next((t for t in commander.targets if t.entity_id == self._accepted[0]), None)
        old_distance = math.hypot(self._accepted[1] - x, self._accepted[2] - y)
        if old is not None and old.alive and distance > .8 * old_distance:
            return 'rejected_small_improvement'
        return None
