"""Generation-bound lane telemetry readiness; local fail-closed before escalation."""
import math

HEALTHY='HEALTHY'
STARTING='STARTING_UNREADY'
STALE='TELEMETRY_STALE'
FAILED='STARTUP_FAILED'
WARNING='MEMORY_THROTTLED'
HARD='MEMORY_HARD_STOP'
EMERGENCY='MEMORY_EMERGENCY'


def update(lane, now, config, memory_config):
    identity=[str(lane.get('job_id')),lane['generation']]
    previous=lane.get('telemetry_identity')
    if previous is not None and previous!=identity:
        for key in ('memory_ready_at','last_valid_memory_at','telemetry_stale_since','first_running_at',
                    'startup_retirement_due','admission_ever_granted','first_warning_at'):
            lane.pop(key,None)
    lane['telemetry_identity']=identity
    if lane.get('scheduler_state')!='RUNNING':
        lane['telemetry_state']='LOST' if lane['status'] in ('LOST','RETIRED') else 'ALLOCATED'
        return lane['telemetry_state']
    lane.setdefault('first_running_at',now)
    sample=lane.get('memory',{});current=sample.get('current');timestamp=sample.get('timestamp',-1e99)
    valid=(lane.get('heartbeat_identity_valid',True) and isinstance(current,(int,float)) and not isinstance(current,bool)
           and math.isfinite(current) and current>=0 and 0<=now-timestamp<=config.memory_fresh_seconds
           and sample.get('state') in ('NORMAL','MEMORY_WARNING','MEMORY_HARD_STOP'))
    if valid:
        lane.setdefault('memory_ready_at',now);lane['last_valid_memory_at']=timestamp
        lane.pop('telemetry_stale_since',None)
        if current>=memory_config.emergency:status=EMERGENCY
        elif current>=memory_config.hard or sample['state']=='MEMORY_HARD_STOP':status=HARD
        elif current>=memory_config.warning or sample['state']=='MEMORY_WARNING':status=WARNING
        else:status=HEALTHY
    elif 'memory_ready_at' not in lane:
        status=FAILED if now-lane['first_running_at']>=config.startup_telemetry_grace else STARTING
    else:
        status=STALE
        lane.setdefault('telemetry_stale_since',min(now,lane['last_valid_memory_at']+config.memory_fresh_seconds))
    lane['telemetry_state']=status
    lane['telemetry_age_seconds']=max(0,now-lane.get('last_valid_memory_at',lane['first_running_at']))
    return status
