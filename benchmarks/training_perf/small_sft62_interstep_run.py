"""Attribute the inter-update gap of one guarded32update training trajectory."""
import json
from pathlib import Path
import statistics as summary_stats

import small_sft62_gradient_abba_run as original
import small_sft62_gradient_abba as policy
from small_sft62_sustained_worker import replace_exact

STAGES=('entry','before_zero','after_zero','before_barrier','after_barrier','after_sync',
    'after_peak_reset','measurement_start','measurement_stop','before_row_write','after_row_write','after_print')


def partition(events):
    rows={}
    for event in events:
        row=rows.setdefault(event['repetition'],{})
        if event['stage'] in row:raise ValueError('Duplicate host stage mark')
        row[event['stage']]=event['ns']
    result=[]
    for repetition in sorted(rows)[:-1]:
        a,b=rows[repetition],rows[repetition+1]
        if set(a)!=set(STAGES) or set(b)!=set(STAGES):raise ValueError('All existing host stage marks required')
        boundaries=[a['measurement_stop'],a['before_row_write'],a['after_row_write'],a['after_print'],
            b['entry'],b['before_zero'],b['after_zero'],b['before_barrier'],b['after_barrier'],b['after_sync'],b['after_peak_reset'],b['measurement_start']]
        labels=('post_energy_bookkeeping','row_JSON_write','stdout_flush','loop_turnaround','schedule_reset',
            'zero_grad','gradient_clear_check','begin_barrier','begin_device_sync','peak_reset','measurement_preamble')
        pieces={name:(end-start)/1e9 for name,start,end in zip(labels,boundaries,boundaries[1:])}
        if min(pieces.values())<0:raise ValueError('Monotonic host marks required')
        whole=(boundaries[-1]-boundaries[0])/1e9
        if abs(sum(pieces.values())-whole)>1e-8:raise ValueError('Every inter-update nanosecond must be partitioned')
        result.append(dict(repetition=repetition,next_repetition=repetition+1,seconds=whole,stages=pieces))
    return result


def summarize(rows):
    selected=[r for r in rows if 5<=r['repetition']<=28]
    return {name:dict(mean_seconds=summary_stats.mean(r['stages'][name] for r in selected),
        max_seconds=max(r['stages'][name] for r in selected),
        mean_after_hash_seconds=summary_stats.mean(r['stages'][name] for r in selected if policy.sampled(r['repetition'])),
        mean_after_unhashed_seconds=summary_stats.mean(r['stages'][name] for r in selected if not policy.sampled(r['repetition'])))
        for name in selected[0]['stages']}


if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ('small_sft62_gradient_abba_model.py','small_sft62_interstep_model.py')])
    exec(compile(text,__file__+':guarded-model','exec'),globals())
    readout=dict(diagnostic_only=True,model_timing_not_qualification=True,ranks=[],
        scope='CPU attribution around existing calls. Each complete gap is partitioned exactly; on/off labels are associations, not causal proof. Original model guards remain; raw timing statistics are retained but cannot qualify an optimization from this instrumented diagnostic.')
    for rank in range(6):
        raw=json.loads((folder/f'rank{rank}.interstep-gaps.json').read_text())
        if len(raw['events'])!=33*len(STAGES):raise ValueError('Exactly33updates x12host marks required')
        rows=partition(raw['events'])
        readout['ranks'].append(dict(rank=rank,summary=summarize(rows),intervals=rows))
    (output/'interstep-readout.json').write_text(json.dumps(readout,indent=2)+'\n')
