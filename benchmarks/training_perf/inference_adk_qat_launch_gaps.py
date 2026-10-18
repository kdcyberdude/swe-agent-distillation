"""Bound host submission gaps using native per-worker Chrome trace correlations."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def analyze(events):
    runtime=defaultdict(list)
    for event in events:
        if event.get('cat')=='cuda_runtime' and event.get('ph')=='X':
            correlation=event.get('args',{}).get('correlation')
            if correlation is not None:
                runtime[correlation].append(event)
    activity=sorted((e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')
                     and e.get('ph')=='X'),key=lambda e:e['ts'])
    if not activity:raise ValueError('No GPU activity')
    gaps=[];end=activity[0]['ts'];busy=0.;matched=0;clock_failures=0
    for event in activity:
        start,stop=event['ts'],event['ts']+event['dur']
        if stop<start:raise ValueError('Negative GPU duration')
        api=runtime.get(event.get('args',{}).get('correlation'),[])
        launch=api[0] if len(api)==1 else None
        if launch:
            matched+=1
            if launch['ts']>start:
                clock_failures+=1;launch=None
        if start>end:
            gap=start-end
            late=max(0.,min(start,launch['ts'])-end) if launch else 0.
            gaps.append(dict(gap_us=gap,submission_late_us=late,
                next_activity=event['name'],launch_api=launch['name'] if launch else None,
                launch_thread=launch.get('tid') if launch else None,
                activity_start_us=start,previous_activity_end_us=end,
                launch_start_us=launch['ts'] if launch else None))
        busy+=max(0.,stop-max(start,end));end=max(end,stop)
    span=end-activity[0]['ts'];gap_us=sum(row['gap_us'] for row in gaps)
    if abs(span-busy-gap_us)>1e-4:raise ValueError('Activity/gap union mismatch')
    late=sum(row['submission_late_us'] for row in gaps)
    largest=sorted(gaps,key=lambda row:-row['gap_us'])[:20]
    cpu=[e for e in events if e.get('cat') in ('cpu_op','user_annotation','cuda_runtime')
         and e.get('ph')=='X']
    for gap in largest:
        scopes=[]
        if gap['launch_thread'] is not None:
            for event in cpu:
                if event.get('tid')!=gap['launch_thread']:continue
                overlap=min(gap['launch_start_us'],event['ts']+event['dur'])-max(gap['previous_activity_end_us'],event['ts'])
                if overlap>0:
                    scopes.append(dict(name=event['name'],category=event['cat'],overlap_us=overlap,
                        event_duration_us=event['dur']))
        gap['overlapping_launch_thread_scopes']=sorted(scopes,key=lambda row:-row['overlap_us'])[:10]
    return dict(activity_count=len(activity),activity_categories=dict(Counter(e['cat'] for e in activity)),
        runtime_matched_count=matched,matched_activity_fraction=matched/len(activity),
        invalid_launch_clock_pairs=clock_failures,span_us=span,activity_union_us=busy,
        gap_us=gap_us,submission_late_us=late,submission_late_fraction_of_span=late/span,
        submission_late_fraction_of_gaps=late/gap_us if gap_us else 0.,
        largest_gaps=largest)


def readout(manifest):
    rows=[]
    for original in json.loads(manifest.read_text())['per_gpu']:
        path=Path(original['trace'])
        with path.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=original['sha256']:raise ValueError('Original trace changed')
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as stream:trace=json.load(stream)
        devices={e['args']['device'] for e in trace['traceEvents'] if e.get('cat')=='kernel'}
        if devices!={original['device']}:raise ValueError('Trace device changed')
        rows.append(dict(device=original['device'],trace=str(path),sha256=digest,
            **analyze(trace['traceEvents'])))
    return dict(per_gpu=rows,scope='Original profiler-affected short spans only. Correlation joins '
        'identify the runtime submission associated with each GPU activity. For an activity-free '
        'gap, only time before its matching launch API begins counts as late host submission. '
        'Copies/memsets are included as GPU activity. Unmatched/ambiguous/invalid-clock joins '
        'receive zero attribution. Residual gaps are unclassified, not proof of GPU bottlenecks. '
        'This does not distinguish CPU scheduling, application computation, I/O or deliberate '
        'dependencies, and does not establish whole-window overhead or an achievable speedup. '
        'Overlapping launch-thread CPU scopes are wall intervals and may contain waits; nested '
        'scopes overlap and must not be added as independent CPU time.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'readout.json').write_text(json.dumps(readout(args.manifest),indent=2)+'\n')
