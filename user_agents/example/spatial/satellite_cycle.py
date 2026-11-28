from math import ceil


class SatelliteCycle:
    def __init__(self, entity_id, public_own_ids):
        self.ordinal = public_own_ids.index(entity_id)
        self.active = False
        self.epoch_start = None
        self.requested = False

    def request(self, step, active, planned_start):
        if self.epoch_start is None:
            self.epoch_start = max(1, ceil(planned_start))
        if self.active and not active:
            self.epoch_start = step
            self.requested = False
        self.active = active
        if active:
            return False
        # 只用公开编号与全员可见的天眼状态。两步一个请求槽，等待观测反馈。
        # 每个单位在每次关闭后只请求一次；额度耗尽后不无限重试。
        if not self.requested and step == self.epoch_start + 2 * self.ordinal:
            self.requested = True
            return True
        return False
