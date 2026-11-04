"""Usable endpoint capacity is the intersection of healthy root attachments."""
from pathlib import Path
from model_services import read


def evaluate(directory,roots,s,endpoints,root_supply,now,*,clock=None,diagnostics=None):
    eligible={k:[] for k in endpoints};states={};beats={};downstream=True
    for root in roots:
        if not root_supply.get(root):continue
        name=Path(root).name;beat=read(Path(directory)/(name+'.consumers.json'),{})
        owner=s.get('support_jobs',{}).get('support-'+name,{})
        # Sample freshness after reading: a concurrent heartbeat may postdate
        # the controller tick that began before this filesystem read.
        observed=clock() if clock is not None else now
        age=observed-beat.get('timestamp',0)
        valid=beat.get('job_id')==owner.get('job_id') and 0<=age<=20
        if diagnostics is not None:
            diagnostics[root]=dict(observed_at=observed,tick_at=now,heartbeat_at=beat.get('timestamp'),
                age=age,valid=valid,job_id=beat.get('job_id'),expected_job_id=owner.get('job_id'),
                roles=beat.get('roles',[]),attached_generations=beat.get('attached_generations',{}))
        downstream &= valid and 'downstream' in beat.get('roles',[])
        beats[root]=(beat,valid)
    for kind,values in endpoints.items():
        for endpoint in values:
            role=f'{kind}-{endpoint.record["replica"]}';generation=endpoint.record['generation']
            attached=all(valid and role in beat.get('roles',[]) and
                ('attached_generations' not in beat or beat['attached_generations'].get(role)==generation)
                for beat,valid in beats.values())
            states[generation]='READY' if attached else 'STARTING_CLIENT_ATTACH'
            if attached:eligible[kind].append(generation)
    return eligible, downstream and all(eligible.values()),states
