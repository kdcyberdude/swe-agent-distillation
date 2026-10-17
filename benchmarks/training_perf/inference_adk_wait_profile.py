"""Split observed provider/tool waits using retained clocks and trajectories."""
import argparse
import json
from pathlib import Path

from inference_adk_readout import sha
from inference_adk_time_profile import occupied


def partition(provider,tools,seconds):
    model,_=occupied(provider,0,seconds);tool,_=occupied(tools,0,seconds)
    combined,_=occupied(provider+tools,0,seconds)
    return dict(provider_seconds=model,observed_tool_seconds=tool,provider_tool_overlap_seconds=model+tool-combined,
        observed_tools_outside_provider_seconds=combined-model,unattributed_seconds=seconds-combined)


def analyze(path):
    r=json.loads(path.read_text())
    if not r['valid_20minute_workload']:raise ValueError('Require audited complete window')
    root=Path(r['run']);window_path=root/'performance/window.json';w=json.loads(window_path.read_text())
    begin=w['start_monotonic'];seconds=w['end_monotonic']-begin;epoch=w['start_clocks']['realtime_ns']/1e9
    provider=[];tools=[];sources=[path,window_path];missing=[];invalid=0
    for episode in sorted((root/'episodes').iterdir()):
        calls=episode/'provider_calls.jsonl'
        if not calls.exists():continue
        starts={};stops={};sources.append(calls)
        for line in calls.open():
            row=json.loads(line)
            if row['type']=='start':starts[row['call_id']]=row['client_started_ns']/1e9-begin
            elif 'finished_ns' in row:stops[row['call_id']]=row['finished_ns']/1e9-begin
        provider += [(at,stops.get(key,seconds)) for key,at in starts.items()]
        trajectory=episode/'trajectory.json'
        if not trajectory.exists():missing.append(episode.name);continue
        sources.append(trajectory)
        for step in json.loads(trajectory.read_text())['steps']:
            if not step.get('tool_calls'):continue
            start=step.get('extra',{}).get('timestamp');end=step.get('observation',{}).get('extra',{}).get('timestamp')
            if start is None or end is None or end<start:invalid+=1;continue
            tools.append((start-epoch,end-epoch))
    after=w['cleanup_after'];first=w['start_clocks']
    drift=((after['realtime_ns']-first['realtime_ns'])-(after['monotonic_ns']-first['monotonic_ns']))/1e9
    return dict(readout=str(path),window_seconds=seconds,**partition(provider,tools,seconds),observed_tool_spans=len(tools),
        episodes_without_final_trajectory=missing,untimed_or_invalid_tool_steps=invalid,realtime_monotonic_drift_seconds=drift,
        scope='Tool intervals use observer timestamps at emitted calls and responses, including tool-dispatch overhead. Missing/interrupted trajectories are not imputed: observed tool time is a lower coverage estimate; unattributed time can also contain missing tools plus setup/grading/orchestration. No claim that missing trajectories executed zero tools. Provider union includes partial calls. This partition is separate from completed-request server prefill/decode and CUDA kernel attribution.',
        evidence_sha256={str(p):sha(p) for p in sources},analysis_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('readouts',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();rows=[analyze(p) for p in args.readouts]
    args.output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps([{k:v for k,v in r.items() if k not in ('evidence_sha256','scope','analysis_sha256')} for r in rows]))
