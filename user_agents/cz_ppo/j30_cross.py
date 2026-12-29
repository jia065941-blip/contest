"""J30. Reallocate coverage, prioritize nearby searchers and track moving public goals."""
from collections import Counter,defaultdict
from math import dist,hypot
from statistics import median

SMALL=('align_55','align_75','align_35','coast_0','lead_0','coast_55','lead_55',
       'left_0','right_0','center_0','left_55','right_55','center_55')
WIDE=('lone_keep','all_keep','cross_keep','short_keep','escort_keep',
      'keep_borrow','keep_ready','keep_strip','keep_pair','keep_fill',
      'all_ready','all_strip','cross_pair')

def domain(compiled):
    from user_agents.cz_ppo import j19_gaps
    if j19_gaps.eligible(compiled):return 'spread'
    if compiled.get('j28_scout'):
        if compiled.get('j29_coast'):return 'long'
        if compiled.get('j25_roles'):return 'thin'
    if compiled.get('j24_transfer') and not compiled.get('j26_edge'):return 'depth'

def propose(compiled,rules,adapter):
    gate=domain(compiled)
    if not gate:return {k:{} for k in rules}
    p=compiled['plan']
    by_ref=defaultdict(lambda:dict(H=[],M=[]))
    lanes=defaultdict(list)
    unit={}
    for u in p['units']:
        k=u['unit_key']
        unit[k]=u
        if u['role']=='L':
            if not u['task'].get('search_keeper'):
                lanes[int(u['task']['lane'])].append((adapter.to_new_point(u['deployment'])[0],k))
        else:by_ref[u['task']['target_ref']][u['role']].append(k)
    n=p['search']['lane_count']
    gap=(adapter.y_max-adapter.y_min)/n
    ret={}
    if gate=='spread':
        def width(t):
            h=by_ref[t]['H']
            return abs(adapter.to_new_point(unit[h[0]]['deployment'])[1]-adapter.to_new_point(unit[h[1]]['deployment'])[1])
        target=max((t['ref'] for t in p['public_targets'] if t['type']==9400 and len(by_ref[t['ref']]['H'])==2 and by_ref[t['ref']]['M']),key=width)
        ms=sorted(by_ref[target]['M'],key=lambda k:unit[k]['target_eta_s'])
        sat=p['satellite']
        for rule in rules:
            a,b=rule.split('_')
            start=sat["planned_trigger_s"]
            starts=[start,max(start+82,round(median(unit[k]['target_eta_s'] for k in ms))-int(b))] if int(b) else []
            subset={'align':[],'left':ms[:1],'right':ms[-1:],'center':ms[1:2]}.get(a,ms)
            ret[rule]=dict(gate=gate,mode=a,reserve=b,roles=[],helpers=subset,lanes=n,l_pool=[],shifts={},
                requests=[sat['requester_unit_key'],*sat['backup_unit_keys'][:4]] if starts else [],starts=starts,
                bindings={k:target for k in subset},watch={k:target for k in ms+by_ref[target]['H']})
        return ret
    sentries={t['ref']:by_ref[t['ref']] for t in p['public_targets'] if t['type']==9600 and len(by_ref[t['ref']]['H'])==1}
    all_h={g['H'][0]:ref for ref,g in sentries.items()}
    moved={k for k,y,d in compiled.get('j28_scout',{}).get('screen',[])}
    pool=[k for k in unit if k.startswith('L')]
    for rule in rules:
        a,b=rule.split('_')
        bindings={k:r for k,r in all_h.items() if a!='keep' and (a!='lone' or not by_ref[r]['M']) and (a!='escort' or by_ref[r]['M'])}
        shifts={}
        if b in ('strip','pair','fill'):
            for i in range(n-1):
                if moved and i%2:continue
                if not moved and b!='fill' and i%2:continue
                for j in ([i,i+1] if b=='pair' else [i if b!='fill' else i+1]):
                    ranked=[k for x,k in sorted(lanes[j],reverse=True) if k not in moved]
                    if len(ranked)<2:continue
                    k=ranked[1] if b!='fill' else ranked[0]
                    shifts[k]=adapter.y_min+(i+1)*gap
        ret[rule]=dict(gate=gate,mode=a,reserve=b,roles=list(bindings),helpers=[],lanes=n,
            l_pool=pool if b in ('ready','borrow') else list(shifts),shifts=shifts,requests=[],starts=[],
            bindings=bindings,watch=all_h)
    return ret

def configure(state,cfg):
    if not cfg:return
    from user_agents.cz_ppo.ultra_flight import vector
    state.compiled['j30_cross']=cfg
    counts=state.j30_counts=Counter()
    native=state.apply_hp
    bound_targets={state.id_by_key[k]:int(state.compiled['target_ids'][ref]) for k,ref in cfg['bindings'].items()}
    mode=cfg['mode']
    shifts=cfg['shifts']
    if not bound_targets and not shifts:return
    def guide(agent,actions):
        result=native(agent,actions)
        uid=agent.entity_id
        k=state.key_by_id[uid]
        obs=agent.public_observation
        step=int(obs['step'])
        if k in shifts and 140<=step<=970:
            task=agent.task
            if (task.get('kind')=='search' and task.get('target_id') is None and not task.get('l_search_gap_repair')
                    and not task.get('waypoint_index',0)):
                for row in result:
                    if row[0]!=2:continue
                    own=vector(obs['self']['pos'])
                    goal=state.adapter.to_new_point(row[2:4].tolist())
                    if goal[0]-own[0]<14000:continue
                    new=state.adapter.bound_new_point([own[0]+12000,shifts[k]])
                    row[2:4]=state.adapter.to_old_point(new)[:2]
                    counts['strip_steps']+=1
        if uid not in bound_targets:return result
        tid=bound_targets[uid]
        if agent.task.get('target_id')!=tid:return result
        own=obs['self']
        tracks=own.get('detectInfo') or {}
        target=tracks.get(tid,tracks.get(str(tid)))
        if not target or 'vel' not in target or 'pos' not in target:return result
        age=step-int(target.get('detected_step',-10000))
        small=cfg['gate']=='spread'
        if not 0<=age<=(24 if small else 2):return result
        here=vector(own['pos'])
        p=vector(target['pos'])
        v=vector(target['vel'])
        d=dist(here,p)
        if d>(6000 if small else 12000):return result
        speed=max(50,hypot(*vector(own.get('vel'))))
        tau=min(10 if mode=='short' else 35,d/speed)
        if small and mode=='coast':
            if age<3:return result
            tau=0.
        vx,vy=v[:2]
        if mode=='cross':
            dx,dy=p[0]-here[0],p[1]-here[1]
            along=(vx*dx+vy*dy)/max(1.,dx*dx+dy*dy)
            vx,vy=vx-along*dx,vy-along*dy
        goal=state.adapter.bound_new_point([p[0]+age*v[0]+tau*vx,p[1]+age*v[1]+tau*vy])
        for row in result:
            if row[0]==4 and int(row[2])==tid:
                row[0]=2
                row[2:4]=state.adapter.to_old_point(goal)[:2]
                counts[k]+=1
        return result
    state.apply_hp=guide

def response(group,state):
    cfg=state.compiled['j30_cross']
    counts=state.j30_counts
    if cfg['starts']:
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
    reserve=cfg['reserve']
    if reserve not in ('ready','borrow'):return
    skill=group.l_strike_conversion
    pool=frozenset(cfg['l_pool'])
    native=skill._candidates
    def choose(step,target,reports,protected_keys,borrowable_keys,used,wave=None):
        rows=native(step,target,reports,protected_keys,borrowable_keys,used,wave)
        if step<780 or not rows or step-target.last_seen_step>5:return rows
        def close(row):
            k=row[2]
            return (k in pool and k in borrowable_keys and row[0] and row[1]<=4800 and row[5] is not None
                    and row[5]>.3 and not (reports[k].get('task') or {}).get('l_search_gap_repair'))
        def cost(row):
            v=reports[row[2]].get('velocity')
            speed=max(25.,min(100.,hypot(*v) if v is not None else 55.))
            c=row[5] if row[5] is not None else -1.
            return row[1]/speed+55*(1-c)+max(0.,row[1]-max(0.,speed**2-35**2)/.44)/28.
        nearby=sorted((r for r in rows if close(r)),key=cost)[:2]
        rest=[r for r in rows if r not in nearby]
        if reserve=='ready':rest.sort(key=lambda r:(r[0],cost(r)))
        if nearby+rest!=rows:counts['reprioritized']+=1
        if nearby:counts['near_borrow']+=1
        return nearby+rest
    skill._candidates=choose
