"""J31. Forward search from launch, phase-limited forward coverage and public task windows."""
from collections import Counter,defaultdict
from statistics import median
from math import dist,hypot

# The first parameter addresses the common satellite schedule. The second
# selects a fixed set of search lanes, or a time-limited scan expansion.
FRONT=('old_front','old_offset','old_back','old_even','old_odd','old_edge','old_middle')
WIDE=FRONT+('old_scan','old_until','old_full','lead_keep','entry_keep','after_keep','coast_keep',
            'entry_scan','after_full','entry_front','coast_offset','lead_edge')
THIN=FRONT+('old_scan','old_double','entry_keep','lead_keep','entry_front','lead_double')
LONG=FRONT+('old_double','entry_keep')
SHORT=('first_keep','second_keep','both_keep','early_keep','close_keep',
       'old_front','old_offset','old_even','old_odd','both_front','both_offset')

def domain(compiled):
    from user_agents.cz_ppo import j20_front
    if j20_front.eligible(compiled):return 'short'
    if compiled.get('j28_scout'):
        if compiled.get('j24_transfer'):return 'long'
        if compiled.get('j25_roles'):return 'thin'
    if compiled.get('j24_transfer') and not compiled.get('j26_edge'):return 'depth'

def propose(compiled,rules,adapter,observation):
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    gate=domain(compiled)
    if not gate:return {r:{} for r in rules}
    p=compiled['plan']
    sat=p['satellite']
    s=round(sat['planned_trigger_s'])
    callers=[sat['requester_unit_key'],*sat['backup_unit_keys'][:4]]
    poly=[list(q[:2]) for q in observation['coordinates']]
    front=max(q[0] for q in poly)
    n=int(p['search']['lane_count'])
    units={u['unit_key']:u for u in p['units']}
    start={k:adapter.to_new_point(u['deployment']) for k,u in units.items()}
    eligible={k:u['task']['lane'] for k,u in units.items() if u['role']=='L'
        and k not in callers and u['task'].get('search_keeper') and start[k][0]<front-15000}
    groups=defaultdict(lambda:dict(H=[],M=[]))
    for k,u in units.items():
        if u['role'] in ('H','M'):groups[u['task']['target_ref']][u['role']].append(k)
    def eta(keys):
        return round(median(units[k]['target_eta_s'] for k in keys))
    sentries=[t['ref'] for t in p['public_targets'] if t['type']==9600]
    watch={k:t for t in sentries for k in groups[t]['H']}
    if gate=='short':
        target=min((t['ref'] for t in p['public_targets'] if t['type']==9400 and
                    len(groups[t['ref']]['H'])==2 and len(groups[t['ref']]['M'])>=3),
                    key=lambda ref:eta(groups[ref]['H']))
        team=groups[target]
        h,m=eta(team['H']),eta(team['M'])
        watch={k:target for k in team['H']+team['M']}
    else:
        t=eta([k for ref in sentries for k in groups[ref]['H']])
    pool=[k for k in units if k.startswith('L')]
    result={}
    for rule in rules:
        a,b=rule.split('_')
        starts=[]
        if a!='old':
            if gate=='short':
                pad={'early':62,'close':24}.get(a,40)
                late=min(s-82,m-pad)
                early=min(late-82,h-pad)
                starts=([early] if a!='second' else [])+([late] if a!='first' else [])+[s]
            elif gate=='thin':
                starts=[round(t*(.36 if a=='entry' else .5)),s-82,s,s+82]
            else:
                starts={'entry':[round(t*.36),s],'lead':[s-82,s],'after':[s,s+82,s+164],
                        'coast':[s,s+260,s+410]}[a]
            assert min(starts)>=0 and all(y-x>=82 for x,y in zip(starts,starts[1:]))
        selected={}
        if b in ('front','offset','back','even','odd','edge','middle','double'):
            for k,i in eligible.items():
                if b=='even' and i%2 or b=='odd' and not i%2:continue
                outside=abs(i+.5-n/2)>=n/4
                if (b=='edge' and not outside) or (b=='middle' and outside):continue
                selected[k]={'offset':1200,'back':3000}.get(b,350)
                if b=='double':
                    followers=[q for q,u in units.items() if q.startswith('L') and q not in callers
                        and u['task']['lane']==i and not u['task'].get('search_keeper')]
                    if followers:selected[min(followers,key=lambda q:start[q][0])]=1650
        used=[xy for k,xy in start.items() if k not in selected]
        moves={}
        for k,depth in selected.items():
            aim=adapter.to_new_point(units[k]['task']['waypoints'][0])
            anchor=_project([front-depth,start[k][1]],poly)
            point=_spread(anchor,aim,poly,0,used)
            moves[k]=[round(c,6) for c in point]
        end={'scan':s,'until':s+80,'full':1801}.get(b,0)
        result[rule]=dict(gate=gate,mode=a,reserve=b,lanes=n,starts=starts,requests=callers if starts else [],
            roles=[],helpers=[],bindings={},watch=watch,moves=moves,scan_until=end,l_pool=pool if end else list(moves))
    return result

def apply(compiled,cfg,adapter,deployment):
    if not cfg:return
    compiled['j31_horizon']=cfg
    by={u['unit_key']:u for u in compiled['plan']['units']}
    for k,pos in cfg['moves'].items():
        u=by[k]
        goal=adapter.to_new_point(u['task']['waypoints'][0])
        u['deployment']=adapter.to_old_point([*pos,3000.])
        u['target_eta_s']=1.06*hypot(dist(pos,goal),3000.)/100.+12
        deployment[compiled['unit_ids'][k]]=tuple(pos)

def configure(state):
    cfg=state.compiled.get('j31_horizon')
    if not cfg:return
    counter=state.j31_counts=Counter(moved=len(cfg['moves']))
    end=cfg['scan_until']
    if not end:return
    repair=state.l_search_gap_repair
    native=repair.assign
    def expand(step,current,protected_keys,repair_budget=None):
        if not 300<=step<end:return native(step,current,protected_keys,repair_budget)
        prior=getattr(repair,'j24_scan',False)
        repair.j24_scan=True
        try:
            res=native(step,current,protected_keys,repair_budget)
            counter['wide_assignments']+=len(res)
            return res
        finally:
            repair.j24_scan=prior
    repair.assign=expand

def response(group,state):
    cfg=state.compiled['j31_horizon']
    if not cfg['starts']:return
    prior=group.prepare
    def schedule(step):
        result=prior(step)
        group.satellite_requests=set()
        for start in cfg['starts']:
            i=int(step-start)
            if not 0<=i<len(cfg['requests']):continue
            uid=state.id_by_key[cfg['requests'][i]]
            item=group.reports.get(uid)
            if item and item[0]['step']==step and not item[0].get('is_using_satellite',False):
                group.satellite_requests.add(uid)
        return result
    group.prepare=schedule

# Stage three. Legal predeployment grouping only.
_old_propose=propose
_old_apply=apply
FORM=('middle','last','pair','apart','support','full','wing','relay','sentry','joint')
WAVE=tuple(a+'_'+b for a in FORM for b in ('keep','cover','second') if (a,b)!=('sentry','second'))

def first_window_load(compiled):
    p=compiled['plan']
    end=p['satellite']['planned_trigger_s']+80
    hives={t['ref'] for t in p['public_targets'] if t['type']==9400}
    by=defaultdict(list)
    for u in p['units']:
        if u['role']=='M' and u['task']['target_ref'] in hives:
            by[u['task']['target_ref']].append(u['target_eta_s'])
    return sum(median(v)<=end for v in by.values())

def propose(compiled,rules,adapter,observation):
    if domain(compiled)!='thin':return _old_propose(compiled,rules,adapter,observation)
    from user_agents.cz_ppo.frontier_plan import _project,_spread
    p=compiled['plan']
    sat=p['satellite']
    callers=[sat['requester_unit_key'],*sat['backup_unit_keys'][:4]]
    poly=[list(q[:2]) for q in observation['coordinates']]
    units={u['unit_key']:u for u in p['units']}
    loc={k:adapter.to_new_point(u['deployment']) for k,u in units.items()}
    pos={t['ref']:adapter.to_new_point(t['position']) for t in p['public_targets']}
    groups=defaultdict(lambda:dict(H=[],M=[]))
    for k,u in units.items():
        if u['role'] in ('H','M'):groups[u['task']['target_ref']][u['role']].append(k)
    def time(k):return units[k]['target_eta_s']
    def intact(t):
        h=groups[t]['H']
        return len(h)==3 and groups[t]['M'] and max(map(time,h))-min(map(time,h))<=20
    target=min((t['ref'] for t in p['public_targets'] if t['type']==9400 and intact(t['ref'])),
               key=lambda r:dist(pos[r],_project(pos[r],poly)))
    sentry=min((t['ref'] for t in p['public_targets'] if t['type']==9600 and len(groups[t['ref']]['H'])==1 and groups[t['ref']]['M']),
        key=lambda r:dist(pos[r],pos[target]))
    hs=sorted(groups[target]['H'],key=time)
    ms=sorted(groups[target]['M'],key=time)
    sh=groups[sentry]['H']
    sm=sorted(groups[sentry]['M'],key=time)
    watch={k:units[k]['task']['target_ref'] for k in hs+ms+sh+sm}
    result={}
    for rule in rules:
        a,b=rule.split('_')
        chosen={'middle':hs[1:2],'last':hs[2:],'pair':hs[1:],'apart':hs[1:],'support':ms,
                'full':hs[1:]+ms,'wing':hs[2:]+ms[:1],'relay':hs[1:2]+ms[-1:],
                'sentry':sh,'joint':hs[2:]+sh}[a]
        used=[q for k,q in loc.items() if k not in chosen]
        moves={}
        times={}
        for k in chosen:
            goal=pos[watch[k]]
            q=_project(goal,poly)
            if k in hs:
                sign=-1 if k==hs[1] else 1
                dy=sign*(13000 if a=='apart' else 700)
            elif k in ms:dy=(ms.index(k)-1)*2400
            else:dy=-500
            xy=_spread(_project([q[0],q[1]+dy],poly),goal,poly,0,used)
            moves[k]=[round(v,6) for v in xy]
            times[k]=1.06*hypot(dist(xy,goal),3000.)/(200 if k[0]=='H' else 120)+12
        starts=[]
        if b!='keep':
            base=list(compiled['j23_sky']['starts'])
            wave=[times[k] for k in chosen if k.startswith('H') or a=='support']
            extra=min(base)-82 if b=='second' else min(min(base)-82,round(median(wave))-40)
            starts=[max(0,extra),*base]
            assert len(starts)<=4 and all(y-x>=82 for x,y in zip(starts,starts[1:]))
        result[rule]=dict(gate='thin',mode=a,reserve=b,lanes=p['search']['lane_count'],starts=starts,
            requests=callers if starts else [],roles=[k for k in chosen if k[0]=='H'],
            helpers=[k for k in chosen if k[0]=='M'],bindings={k:watch[k] for k in chosen},
            watch=watch,moves=moves,times=times,l_pool=[],scan_until=0)
    return result

def apply(compiled,cfg,adapter,deployment):
    if not cfg or cfg['gate']!='thin':return _old_apply(compiled,cfg,adapter,deployment)
    compiled['j31_horizon']=cfg
    by={u['unit_key']:u for u in compiled['plan']['units']}
    for k,pos in cfg['moves'].items():
        u=by[k]
        u['deployment']=adapter.to_old_point([*pos,3000.])
        u['target_eta_s']=u['task']['planned_eta_s']=cfg['times'][k]
        deployment[compiled['unit_ids'][k]]=tuple(pos)
