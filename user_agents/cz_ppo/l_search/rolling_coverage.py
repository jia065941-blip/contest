"""Rolling local coverage leases; all inputs are public geometry or legal reports."""
from collections import defaultdict
from math import ceil, hypot

from .gap_repair import ComponentGapRepair, GapRepairAssignment
from .j3_review_grace import review_first_grace
from .j9_peer import peer_review
from .j10_early import early_review
from .j4_scope_policy import choose_committed_scope


class RollingCoverageRepair(ComponentGapRepair):
    def __init__(self, adapter, *, enabled=False, reserved_keys=frozenset()):
        super().__init__(adapter, enabled=enabled, conservative_coverage=True,
            trigger_step=300, trigger_progress=0.0, assignments_per_component=2,
            minimum_component_searchers=4, max_route_distance_m=16000,
            reserved_keys=frozenset(reserved_keys))
        self.history = []
        self.leased_cells = {}
        self.last_decision = {}
        self.cooldown = {}
        self.release_events = []
        self.metrics.update(tiles_considered=0, active_limit_blocks=0)

    def protected_keys(self, current):
        """A lease ends on actual cell coverage or timeout, not waypoint proximity."""
        if not self.enabled:
            return frozenset()
        covered = set().union(*(self.covered_by_unit.get(k,set()) for k in current))
        active = set()
        for key, lease in list(self.assignments.items()):
            if key not in current:
                continue  # Absence is not proof of death, nor globally shared knowledge.
            step = self.latest_sample.get(key,(lease.assigned_step,0,0))[0]
            task = current[key].get('task') or {}
            reason = None
            if (current[key].get('ultra_flight_budget') or {}).get('strike_ready'):
                reason = 'flight_budget_reserve'
            elif self.leased_cells[key] <= covered:
                reason = 'covered'
            elif step >= lease.deadline_step:
                reason = 'timeout'
            elif task.get('target_id') is not None:
                reason = 'retasked'
            reason, release_coverage = review_first_grace(
                self, current, covered, key, lease, step, reason)
            reason = peer_review(self, current, covered, key, lease, step, reason)
            reason = early_review(self, current, covered, key, lease, step, reason)
            if reason:
                self.release_events.append(dict(unit_key=key,step=step,reason=reason,
                    remaining_cells=len(self.leased_cells[key]-release_coverage)))
                if reason == 'no_progress':
                    self.metrics['released_without_progress'] = (
                        self.metrics.get('released_without_progress', 0) + 1)
                else:
                    self.metrics['completed' if reason=='covered' else 'timed_out'] += 1
                self.cooldown[key] = step + 50
                del self.assignments[key]
                del self.leased_cells[key]
            else:
                active.add(key)
        return frozenset(active)

    from .j6_preview import assign

    def _j5_assign(self, step, current, protected_keys, repair_budget=None, *, preview=False):
        if not self.enabled or step < self.trigger_step or (step-self.trigger_step)%25:
            return ()
        members=tuple(sorted(k for k in current if k.startswith('L')))
        if self.last_decision.get(members)==step:
            return ()
        self.last_decision[members]=step
        active=self.protected_keys(current)
        free=[k for k in members if k not in protected_keys and k not in active
              and k not in self.reserved_keys and k not in self.assignments
              and step>=self.cooldown.get(k,0)
              and (current[k].get('task') or {}).get('kind')=='search'
              and (current[k].get('task') or {}).get('target_id') is None]
        # Reserve free search/attack capacity; cap simultaneous deviations, not lifetime count.
        limit=min(2, max(0,len(free)//4-len(active)),
                  repair_budget if repair_budget is not None else len(free))
        if limit<=0:
            self.metrics['active_limit_blocks']+=1
            return ()
        covered=set().union(*(self.covered_by_unit.get(k,set()) for k in members))
        claimed=set().union(*(self.leased_cells[k] for k in active))
        xs=sorted(self.latest_xy[k][0] for k in members if k in self.latest_xy)
        if not xs:
            return ()
        front=xs[int(.65*(len(xs)-1))]+3000
        if getattr(self, 'j24_scan', False):
            front=max(front,max(xs)+self.max_route_distance_m)
        rear=min(self.latest_xy[k][0] for k in free if k in self.latest_xy)-1000
        # 8 km x 2 km tiles preserve tractable routes even for giant connected holes.
        tiles=defaultdict(list)
        for ix in range(self.nx):
            x,_=self._center((ix,0))
            if not rear<=x<=front:
                continue
            for iy in range(self.ny):
                cell=(ix,iy)
                if cell not in covered and cell not in claimed:
                    tiles[(ix//8,iy//2)].append(cell)
        self.metrics['tiles_considered']+=len(tiles)
        options=[]
        for tile,cells in tiles.items():
            for key in free:
                route=self._route_for(step,key,cells,current[key])
                if route is not None:
                    entry,exit_cell,distance=route
                    options.append((distance/max(1,len(cells)),tile,key,entry,exit_cell,distance))
        def make(tile, key, entry, exit_cell, distance):
            # The route covers a narrow strip; only claim cells in its forward extent.
            cells={c for c in tiles[tile] if c[0]>=entry[0]}
            points=tuple(tuple(self.adapter.to_old_point([*self._center(c),0])[:2])
                         for c in dict.fromkeys((entry,exit_cell)))
            lease=GapRepairAssignment(key,len(members),len(cells),entry,exit_cell,points,
                step,step+ceil(distance/100*1.3)+35,distance)
            return lease, cells

        used=set(); chosen=set(); created=[]
        if preview:
            from .j6_preview import select_preview
            ranked = select_preview(self, step, current, options, tiles)
            if limit >= 2 and len(ranked) == 1 and not getattr(self, "_j8_used", False):
                first = ranked[0]
                spare = [row for row in options if row[1] != first[1] and row[2] != first[2]]
                ranked += select_preview(self, step, current, spare, tiles)
        else:
            ranked = choose_committed_scope(options, tiles, limit)
            from .j7_third import extend
            ranked, limit = extend(self, step, current, ranked, options, tiles, free, active, repair_budget, limit)
            from .j11_fourth import extend_once
            ranked, limit = extend_once(self, step, current, ranked, options, tiles, free, active, repair_budget, limit)
        for _,tile,key,entry,exit_cell,distance in ranked:
            if key in used or tile in chosen:
                continue
            lease, cells = make(tile, key, entry, exit_cell, distance)
            self.assignments[key]=lease
            self.leased_cells[key]=cells
            self.history.append(lease)
            created.append(lease); used.add(key); chosen.add(tile)
            if len(created)>=limit:
                break
        self.metrics['assignments']+=len(created)
        return tuple(created)

    def audit(self):
        data=super().audit()
        data.update(version='V5-S',conservative_coverage=True,lifetime_assignment_cap=None,
            reserved_keys=sorted(self.reserved_keys),
            tile_size_m=[8000,2000],lease_releases=self.release_events,
            assignment_history=[dict(unit_key=x.unit_key,assigned_step=x.assigned_step,
                deadline_step=x.deadline_step,entry_cell=x.entry_cell,exit_cell=x.exit_cell,
                hole_cells=x.hole_cells,route_distance_m=x.route_distance_m) for x in self.history])
        return data
