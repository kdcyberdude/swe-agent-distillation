"""Separate native API demand from observed resident-request availability."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
proof=HERE/'partial_prefill_warmed_closed_audit_v1.json';closed=json.loads(proof.read_text());assert closed['warmed_partial_prefill_native_qualified']
native=closed['native_diagnostic'];run=Path(closed['run']);summary=native['summary']
a,b=[round(summary[key]*10**9) for key in ('measured_start_monotonic','measured_end_monotonic')];assert b-a==600*10**9
starts={};stops={};paths=sorted((run/'episodes').glob('*/provider_calls.jsonl'))
for path in paths:
    for row in map(json.loads,path.read_text().splitlines()):
        key=path.parent.name+':'+str(row['call_id'])
        if row['type']=='start':assert key not in starts;starts[key]=row['model_started_ns']
        elif row['type'] in ('finish','error'):assert key not in stops;stops[key]=row['finished_ns']
changes=defaultdict(int)
for key,left in starts.items():
    right=stops.get(key,b)
    if left>=b or right<=a:continue
    changes[max(a,left)]+=1;changes[min(b,right)]-=1
active=0;previous=a;durations=defaultdict(int)
for stamp,delta in sorted(changes.items()):
    durations[active]+=stamp-previous;active+=delta;previous=stamp
assert active==0 and previous==b and sum(durations.values())==b-a
mean_active=sum(n*t for n,t in durations.items())/(b-a)
steps_path=run/'request_pipeline_steps.jsonl';steps=[row for row in map(json.loads,steps_path.read_text().splitlines()) if row['phase']=='MTP4_native_ADK12']
assert steps and all(left['monotonic_ns']<=right['monotonic_ns'] for left,right in zip(steps,steps[1:]))
initial=max((row for row in steps if row['monotonic_ns']<=a),key=lambda row:row['monotonic_ns'])
inside=[row for row in steps if a<row['monotonic_ns']<b];observations=[initial]+inside
resident=defaultdict(int);waiting=defaultdict(int)
for i,row in enumerate(observations):
    left=max(a,row['monotonic_ns']);right=observations[i+1]['monotonic_ns'] if i+1<len(observations) else b
    resident[row['running']]+=right-left;waiting[row['waiting']]+=right-left
assert sum(resident.values())==sum(waiting.values())==b-a
kinds=Counter();tokens=Counter()
for row in inside:
    if not row['scheduled']:kind='coalesced_empty' if row['coalesced_empty'] else 'other_empty'
    elif set(row['scheduled'])<=set(row['pure_decode_request_ids']):kind='paired_decode' if len(row['scheduled'])==2 else 'singleton_decode'
    else:kind='singleton_prefill';assert len(row['scheduled'])==1
    kinds[kind]+=1;tokens[kind]+=row['total_tokens']
report=dict(native600_API_mean_active_requests=mean_active,
    API_fraction_at_least12_active=sum(t for n,t in durations.items() if n>=12)/(b-a),
    API_demand_seconds_by_count={str(n):t/1e9 for n,t in sorted(durations.items())},
    observed_scheduler_mean_running=sum(n*t for n,t in resident.items())/(b-a),
    observed_scheduler_fraction_running12=resident[12]/(b-a),
    observed_scheduler_waiting_seconds_by_count={str(n):t/1e9 for n,t in sorted(waiting.items())},
    issued_scheduler_batch_kinds=dict(kinds),issued_target_query_tokens_by_kind=dict(tokens),
    source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__).resolve(),proof,steps_path]+paths},
    scope='Exact native provider start-to-finish/error demand intervals, clipped to the fixed600s. Resident/waiting values hold scheduler observations until the next recorded step; they are not a GPU occupancy measure. Issued queries include rejected/discarded work and earn no useful-FLOP credit. Demand helps distinguish extra actor backlog from changing engine resident capacity; it does not predict a speedup or prove a hardware limit.')
(HERE/'partial_prefill_warmed_request_availability_v1.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','scope')},indent=2))
