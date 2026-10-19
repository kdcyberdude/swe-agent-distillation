"""Profile an audited ADK window without rerunning model inference."""
import argparse
import json
from pathlib import Path

from inference_adk_readout import metric,sha


def occupied(intervals,begin,end):
    events=[]
    for start,stop in intervals:
        left,right=max(begin,start),min(end,stop)
        if left<right:events.extend(((left,1),(right,-1)))
    active=peak=0;covered=0.;previous=begin
    for at,change in sorted(events):
        if active:covered+=at-previous
        active+=change;peak=max(peak,active);previous=at
    return covered,peak


def analyze(path):
    readout=json.loads(path.read_text())
    if not readout['valid_20minute_workload']:raise ValueError('Require audited complete workload')
    root=Path(readout['run']);window_path=root/'performance/window.json'
    window=json.loads(window_path.read_text());begin,end=window['start_monotonic'],window['end_monotonic']
    starts={};stops={};inputs=[path,window_path]
    for source in sorted((root/'episodes').glob('*/provider_calls.jsonl')):
        inputs.append(source)
        for line in source.open():
            row=json.loads(line)
            if row['type']=='start':starts[row['call_id']]=row['client_started_ns']/1e9
            elif 'finished_ns' in row:stops[row['call_id']]=row['finished_ns']/1e9
    coverage,concurrency=occupied([(at,stops.get(key,end)) for key,at in starts.items()],begin,end)
    source=root/'performance/server_metrics.jsonl';inputs.append(source)
    first=next(json.loads(line) for line in source.open() if 'metrics' in json.loads(line))
    last=readout['request_metrics']['server_endpoint_before']
    delta=lambda name:metric(last['metrics'],name)-metric(first['metrics'],name)
    phases={name:delta('request_'+name+'_time_seconds_sum') for name in ('prefill','decode','queue')}
    queries,hits=delta('prefix_cache_queries_total'),delta('prefix_cache_hits_total')
    return dict(readout=str(path),window_seconds=end-begin,provider_occupied_wall_seconds=coverage,
        provider_max_concurrency=concurrency,outside_provider_wall_seconds=end-begin-coverage,
        completed_request_phase_seconds=phases,
        completed_request_phase_fraction_of_window={k:v/(end-begin) for k,v in phases.items()},
        completed_request_counter_join=readout['request_metrics']['completed_call_latency_counter_join'],
        prefix_cache=dict(queried_tokens=queries,hit_tokens=hits,hit_fraction=hits/queries if queries else None),
        preemptions=delta('num_preemptions_total'),
        scope='Provider occupancy is a clipped interval union including partial/cancelled calls. Outside-provider time includes tools, setup, grading and orchestration; these are not separately attributed. Server phases cover completed calls only and include GPU execution/communication/host waits; they are not additive with provider occupancy or a kernel profile. Different trajectories do not establish matched-workload gains.',
        evidence_sha256={str(p):sha(p) for p in inputs},analysis_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('readouts',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    result=[analyze(p) for p in args.readouts];args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('evidence_sha256','scope')} for r in result]))
