import unittest
from math import hypot
from user_agents.cz_ppo.l_search.rolling_coverage import RollingCoverageRepair
from user_agents.cz_ppo.l_search.lane_guard import LaneSearchGuard
from test_l_search_gap_repair import _Adapter, _reports, _moving_observations


class RollingTest(unittest.TestCase):
    def test_partial_boundary_and_full_cell_coverage(self):
        class Partial(_Adapter):
            x_max=20500
        r=RollingCoverageRepair(Partial(),enabled=True)
        self.assertEqual(r.nx,21)
        self.assertEqual(r._center((20,0)),(20250,500))
        r.observe(1,{'L0':{'position':[0,500,0]}})
        # Cell centre is within 3km, but its far corner is outside the footprint.
        self.assertNotIn((2,0),r.covered_by_unit['L0'])
        r.observe(2,{'L1':{'position':[500,500,3100]}})
        self.assertNotIn('L1',r.covered_by_unit)

    def test_large_hole_split_and_attack_reserve(self):
        r=RollingCoverageRepair(_Adapter(),enabled=True)
        cur=_reports(x=5000)
        _moving_observations(r,cur,300)
        r.covered_by_unit={k:set() for k in cur}
        rows=r.assign(300,cur,frozenset({'L000'}),repair_budget=1)
        self.assertEqual(len(rows),1)
        self.assertNotEqual(rows[0].unit_key,'L000')
        self.assertLessEqual(rows[0].hole_cells,16)
        self.assertEqual(r.assign(300,cur,frozenset()),())
        self.assertEqual(r.assign(325,cur,frozenset(),repair_budget=0),())

    def test_timeout_can_be_reassigned_and_not_false_completion(self):
        r=RollingCoverageRepair(_Adapter(),enabled=True)
        cur=_reports(x=5000)
        _moving_observations(r,cur,300)
        r.covered_by_unit={k:set() for k in cur}
        row=r.assign(300,cur,frozenset(),1)[0]
        key=row.unit_key
        # Being near a waypoint alone is not proof that all claimed cells were seen.
        r.latest_xy[key]=r._center(row.exit_cell)
        self.assertIn(key,r.protected_keys(cur))
        r.latest_sample[key]=(row.deadline_step,5000,5000)
        r.protected_keys(cur)
        self.assertNotIn(key,r.assignments)
        self.assertEqual(r.release_events[-1]['reason'],'timeout')
        step=((row.deadline_step+74)//25)*25
        _moving_observations(r,cur,step)
        r.covered_by_unit={k:set() for k in cur}
        for other in cur:
            if other!=key:
                cur[other]['remaining_life_s']=0
        # No permanent used-once exclusion: the original key is eligible again.
        rows=r.assign(step,cur,frozenset(),1)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0].unit_key,key)

    def test_other_component_coverage_does_not_finish_lease(self):
        r=RollingCoverageRepair(_Adapter(),enabled=True)
        cur=_reports(x=5000)
        _moving_observations(r,cur,300)
        r.covered_by_unit={k:set() for k in cur}
        row=r.assign(300,cur,frozenset(),1)[0]
        r.covered_by_unit['L999']=set(r.leased_cells[row.unit_key])
        self.assertIn(row.unit_key,r.protected_keys(cur))
        r.covered_by_unit[row.unit_key]=set(r.leased_cells[row.unit_key])
        self.assertNotIn(row.unit_key,r.protected_keys(cur))

    def test_lane_guard_releases_finished_route(self):
        plan={'search':{'lane_count':1},'units':[{'role':'L','unit_key':'L000','task':{'lane':0}}]}
        g=LaneSearchGuard(plan,enabled=True,release_completed=True,
                         distance_fn=lambda a,b:hypot(a[0]-b[0],a[1]-b[1]))
        cur={'L000':{'position':[0,0,0],'task':{'kind':'search','target_id':None,
             'waypoints':[[10000,0]],'waypoint_index':0}}}
        self.assertIn('L000',g.decision(cur).protected_keys)
        cur['L000']['position']=[9500,0,0]
        self.assertNotIn('L000',g.decision(cur).protected_keys)


if __name__=='__main__':
    unittest.main()
