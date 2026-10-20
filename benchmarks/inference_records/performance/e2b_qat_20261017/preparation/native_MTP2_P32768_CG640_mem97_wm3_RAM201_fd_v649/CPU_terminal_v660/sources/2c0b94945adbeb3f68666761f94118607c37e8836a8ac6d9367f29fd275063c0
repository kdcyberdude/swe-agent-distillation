"""Audit first offered inference per actor lane from retained original records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics


def run(index,occupancy,warmup,output):
    root=Path(__file__).resolve().parents[2]
    evidence=json.loads(index.read_text());window=json.loads(occupancy.read_text())['window']
    begin,end=window['start_monotonic'],window['end_monotonic'];origin=begin-warmup
    lanes=set();first={};checked={}
    for snapshot in evidence['snapshots']:
        match=re.search(r'--r(\d+)-lane(\d+)(?:/|$)',snapshot['source_directory'])
        if match is None:raise ValueError('Missing original rank/lane affinity')
        lane=tuple(map(int,match.groups()));lanes.add(lane)
        path=root/snapshot['manifest'];manifest=json.loads(path.read_text())
        if manifest['snapshot_sha256']!=snapshot['snapshot_sha256']:
            raise ValueError('Retained snapshot identity changed')
        stored=manifest['files'].get('provider_calls.jsonl')
        if stored is None:continue
        digest=stored['sha256']
        if digest not in checked:
            if stored['stored_paths']!=['provider_calls.jsonl']:
                raise ValueError('This bounded audit requires one original provider JSONL file')
            data=(path.parent/'provider_calls.jsonl').read_bytes()
            if len(data)!=stored['bytes'] or hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError('Original provider bytes changed')
            starts=[row['model_started_ns']/1e9 for row in map(json.loads,data.splitlines()) if row['type']=='start']
            checked[digest]=min(starts) if starts else None
        value=checked[digest]
        if value is not None:first[lane]=min(first.get(lane,value),value)
    if lanes!={(rank,lane) for rank in range(6) for lane in range(128)}:
        raise ValueError('Require all original B128x6 actor affinities')
    reports=[]
    for rank in range(6):
        times=sorted(value-origin for lane,value in first.items() if lane[0]==rank)
        reports.append(dict(rank=rank,declared_lanes=128,lanes_with_provider_start=len(times),
            offered_by_measurement_start=sum(t<=warmup for t in times),
            offered_by_measurement_end=sum(t<=end-origin for t in times),
            first_offer_seconds=dict(min=times[0],median=statistics.median(times),max=times[-1]) if times else None,
            cumulative_offered_by_seconds={str(t):sum(value<=t for value in times) for t in range(0,int(end-origin)+1,60)}))
    output.mkdir(exist_ok=False)
    result=dict(passed=True,original_provider_payloads_checked=len(checked),retained_snapshots=len(evidence['snapshots']),
        warmup_seconds=warmup,measured_seconds=end-begin,per_rank=reports,
        scope='First retained provider model-start timestamp per original actor lane across all attempts. '
        'Bytes checked against retention manifests. This proves offered inference began, not GPU execution or continuous readiness. '
        'Missing offers cannot identify which setup/tool/host stage caused delay. No GPU/quality/MFU work is credited, '
        'and these overlapping waits cannot be subtracted from full-wall measurements.')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--occupancy',type=Path,required=True);parser.add_argument('--warmup',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args.index,args.occupancy,args.warmup,args.output)
