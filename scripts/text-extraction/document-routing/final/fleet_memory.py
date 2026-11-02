"""Advisory fleet memory risk; allocation-local memory_guard remains authoritative.

A strict majority of warnings is evidence of breadth, never a veto alone. It
must coincide with the upper distribution entering the final half of the
warning-to-hard headroom, or a rising median warning-lane slope forecasting
HARD within the existing healthy dwell. Repeated early warnings in a majority
of a new-lane cohort (at least two independent lanes) are another systemic
signal. The minimum fleet size avoids declaring one long PDF systemic.

The allocated-lane envelope is enforced separately by elastic_capacity; this
module never raises thresholds or authorizes an individual lane to admit.
"""
import math
import statistics
from collections import Counter
from telemetry_lifecycle import update,HEALTHY,STARTING,STALE,FAILED,WARNING,HARD,EMERGENCY
from memory_guard import Config as MemoryConfig


def quantile(values, fraction):
    values=sorted(values)
    return values[min(len(values)-1,math.ceil((len(values)-1)*fraction))] if values else None


def evaluate(state, lanes, now, config):
    memory_config=MemoryConfig();history=state.setdefault('fleet_memory_history',{})
    values=[];warnings=[];fresh=[];hard=[];unsafe_nodes=[];new=[];early=[];slopes=[]
    starting=[];stale=[];failed=[];established=[];persistent=[]
    for name,lane in lanes.items():
        lifecycle=update(lane,now,config,memory_config)
        if lane['status'] in ('LOST','RETIRED') or lane.get('scheduler_state')!='RUNNING':continue
        if lifecycle==STARTING:starting.append(name);continue
        if lifecycle==FAILED:failed.append(name);continue
        if lane.get('memory_ready_at') is not None:established.append(name)
        if lifecycle==STALE:
            stale.append(name)
            if now-lane['telemetry_stale_since']>=config.telemetry_stale_grace:persistent.append(name)
            continue
        sample=lane.get('memory',{});timestamp=sample['timestamp']
        fresh.append(name);current=sample['current'];values.append(current)
        old=history.get(name,{});slope=old.get('slope',0)
        if old.get('generation')!=lane['generation']:slope=0
        elif timestamp>old.get('timestamp',timestamp):
            dt=timestamp-old['timestamp']
            slope=(current-old['current'])/dt if dt<=config.telemetry_grace else 0
        history[name]=dict(generation=lane['generation'],timestamp=timestamp,current=current,slope=slope)
        slopes.append(slope)
        if sample.get('node_available',memory_config.node_floor)<memory_config.node_floor:unsafe_nodes.append(name)
        if lifecycle in (HARD,EMERGENCY):hard.append(name)
        if lifecycle==WARNING:
            warnings.append(name)
            lane.setdefault('first_warning_at',now)
        if now-lane['first_running_at']<=config.productivity_window:
            new.append(name)
            if lane.get('first_warning_at',float('inf'))-lane['first_running_at']<=config.productivity_window:early.append(name)
    fraction=len(warnings)/len(fresh) if fresh else 0
    broad=len(fresh)>=config.fleet_memory_min_lanes and fraction>config.fleet_memory_warning_fraction
    p95=quantile(values,.95)
    near_hard=memory_config.warning+(memory_config.hard-memory_config.warning)*config.fleet_memory_headroom_fraction
    warning_slopes=[history[n]['slope'] for n in warnings]
    slope=statistics.median(warning_slopes) if warning_slopes else 0
    forecast=(p95 or 0)+max(0,slope)*config.healthy_dwell
    repeated_early=(len(early)>=2 and len(early)/max(1,len(new))>config.fleet_memory_warning_fraction)
    reasons=[]
    if hard:reasons.append('hard_memory')
    if unsafe_nodes:reasons.append('node_memory_floor')
    stale_fraction=len(persistent)/max(1,len(established))
    if len(persistent)>=2 and stale_fraction>config.fleet_telemetry_stale_fraction:
        reasons.append('widespread_persistent_established_telemetry_loss')
    nodes=Counter(lanes[n].get('node') for n in persistent if lanes[n].get('node'))
    if any(n>=2 for n in nodes.values()):reasons.append('correlated_persistent_node_telemetry_loss')
    if broad and p95 is not None and p95>=near_hard:reasons.append('widespread_near_hard')
    if broad and slope>0 and forecast>=memory_config.hard:reasons.append('widespread_rising_toward_hard')
    if repeated_early:reasons.append('repeated_new_lane_warnings')
    return dict(systemic=bool(reasons),reasons=reasons,warning_lanes=len(warnings),warning_fraction=fraction,
                strict_majority_threshold=config.fleet_memory_warning_fraction,minimum_distribution_lanes=config.fleet_memory_min_lanes,
                sampled_lanes=len(fresh),hard_lanes=len(hard),starting_unready_lanes=len(starting),telemetry_stale_lanes=len(stale),startup_failed_lanes=len(failed),established_lanes=len(established),persistent_stale_lanes=len(persistent),persistent_stale_fraction=stale_fraction,telemetry_stale_grace_seconds=config.telemetry_stale_grace,early_warning_lanes=len(early),new_lanes=len(new),
                charged_memory_median=quantile(values,.5),charged_memory_p90=quantile(values,.9),charged_memory_p95=p95,
                charged_memory_max=max(values,default=0),charged_memory_sum=sum(values),median_warning_slope_bytes_sec=slope,
                p95_forecast_bytes=forecast,forecast_horizon_seconds=config.healthy_dwell,near_hard_bytes=near_hard)
