"""Summarize only terminal, independently audited, instrumented full-model execution."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
HERE=Path(__file__).resolve().parent
LABEL='adk-e2b-full-step-20261017-v67'


def load(path):return json.loads(Path(path).read_text())


def main():
    receipt=load(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL/'receipt.json')
    assert receipt['finished_utc'] and type(receipt['exit_code']) is int
    audit=load(REC/'e2b_full_step_v67/closed_audit.json')
    run=ART/'e2b_full_step_v67'
    integration=run/'generation/integration'
    rows=[json.loads(row) for row in (run/'generation/outputs.jsonl').read_text().splitlines()]
    target=rows[-1]
    result=dict(full_quality=False,speed_qualified=False,final600s_pair=False,
        terminal_exit_code=receipt['exit_code'],fresh_native_tokens=len(target['token_ids']),
        registered_tensors_equal=audit['registered_tensors_equal'],
        original_KV_copies_verified=audit['native_cache_verified'],
        strict_full_model_trace_passed=audit['actual_full_model_trace_verified'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    last=integration/'last_actual_step.json'
    if last.exists():
        step=load(last)
        partial=load(integration/'candidate/partial.json')['token_ids']
        assert partial==target['token_ids'][:len(partial)]
        matches=step['index']<len(target['token_ids']) and step['actual_token']==target['token_ids'][step['index']]
        result.update(returned_partial_tokens=len(partial),model_predictions_matched=step['index'] if matches else step['index']-1,
            last_predicted_token_matched=matches)
    early=integration/'early_speed_screen.json'
    if early.exists():
        screen=load(early)
        result['short_debug_screen']=screen
        result['mean_debug_step_ms']=statistics.mean(screen['candidate_step_seconds'])*1000
        result['mean_launch_sync_upper_ms']=statistics.mean(screen['candidate_launch_sync_upper_seconds'])*1000
    if audit['actual_full_model_trace_verified']:
        trace=audit['trace']
        result['first_launch_sync_upper_ms']=trace['host_upper_bound_ns']/1e6
        result['profiled_GPU_event_span_ms']=trace['GPU_minimal_circular_span_ns']/1e6
        groups=collections.defaultdict(list)
        for path in (run/'mpk').glob('*.csv'):
            with path.open() as stream:
                for row in csv.DictReader(stream):groups[row['task_type_name']].append(int(row['duration_ns']))
        result['instrumented_task_durations']={name:dict(count=len(values),sum_ms=sum(values)/1e6,
            median_us=statistics.median(values)/1e3,max_us=max(values)/1e3) for name,values in groups.items()}
        result['timing_scope']='Profiled short diagnostic only. Event span covers recorded tasks; task sums overlap across blocks. Host launch/sync is an upper bound. No isolated full-kernel time, per-edge proof, MFU, bandwidth or final ten-minute comparison.'
    queue=[str(ROOT/'benchmarks/.venv/bin/python'),'-B',str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status']
    state=json.loads(subprocess.check_output(queue,text=True))
    (HERE/'completion_queue_status.json').write_text(json.dumps(state,indent=2)+'\n')
    with (HERE/'profile_readout.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:result[key] for key in ('model_predictions_matched','strict_full_model_trace_passed','mean_debug_step_ms','mean_launch_sync_upper_ms') if key in result}))


if __name__=='__main__':main()
