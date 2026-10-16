"""Default-off closed small2 reader; native bounds and counter failures remain separate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
from types import FunctionType

large = __import__('baseline32k-large-SFT600-observer-query600-readout-v1')
controller = __import__('baseline32k-small-SFT600-observer-query600-controller-v2')
worker = controller.worker
read, sha, require, metric = large.read, large.sha, large.require, large.metric
# Only the actual original small collector's target period differs. Window
# containment/coverage/clock/byte accounting is the exact frozen large reader.
original = large.counter_windows.__code__
require(sum(type(value) is int and value == 20_000_000 for value in original.co_consts) == 1,
    'One frozen original target-period guard')
old_message = 'Actual original rank/UUID/20ms PM identity'
new_message = 'Actual original rank/UUID/10ms PM identity'
constants = tuple(10_000_000 if type(value) is int and value == 20_000_000 else new_message if value == old_message else value
    for value in original.co_consts)
require(tuple(20_000_000 if type(value) is int and value == 10_000_000 else old_message if value == new_message else value
    for value in constants) == original.co_consts,
    'Complete counter guard constant inverse; all counter arithmetic unchanged')
counter_windows = FunctionType(original.replace(co_consts=constants),large.counter_windows.__globals__,'counter_windows')


def analyze(job):
    job=Path(job).resolve();output=job/'worker';evidence={}
    def metadata(path,cap=4*2**20):
        value=read(path,cap);evidence[str(path)]=sha(path);return value
    manifest,launch,receipt=[metadata(job/name) for name in ('job.json','launch.json','receipt.json')]
    require(receipt.get('exit_code') is not None and receipt.get('finished_utc'),'Actual closed receipt required; no polling')
    require(manifest['label'] == 'baseline32k-small-SFT600-original-query600-v2'
        and manifest['gpus'] == launch['gpus'] == list(range(6))
        and manifest['environment']['PYTORCH_ALLOC_CONF'] == 'expandable_segments:True'
        and manifest['source_sha256'] == launch['source_sha256']
        and sha(job/'job.json') == launch['job_sha256'],'Actual corrected original all6 launch identity')
    for name,digest in manifest['source_sha256'].items():require(sha(job/'sources'/digest) == digest,'Retained source archive: '+name)
    AP_digest=manifest['source_sha256'][str(worker.AP)]
    prep=metadata(job/'sources'/manifest['source_sha256'][str(worker.PREP)])
    plan=metadata(job/'sources'/AP_digest)
    require(set(plan) == set(prep)|{'root_admission'} and prep['default_off'] and not prep['dispatch_allowed']
        and not plan['default_off'] and plan['dispatch_allowed'] and plan['root_admission']['admitted']
        and all(plan[key] == value for key,value in prep.items() if key not in ('default_off','dispatch_allowed'))
        and plan['observer'] == worker.OBSERVER
        and all(manifest['source_sha256'].get(name) == digest for name,digest in plan['source_sha256'].items()),
        'Actual protected small2 original recipe/admitted sources retained')
    reference=plan['root_admission']['review']
    require(manifest['source_sha256'][reference['path']] == reference['sha256'],'Actual root review archive join')
    review=metadata(job/'sources'/reference['sha256'])
    require(all(manifest['source_sha256'].get(name) == digest for name,digest in review['additional_source_sha256'].items()),
        'Actual original installed/local endpoint closure retained')
    summary=metadata(output/'summary.json') if (output/'summary.json').is_file() else {}
    report=dict(schema='baseline32k_small_SFT600_query600_closed_readout_v2',closed=True,
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),label=job.name,queue_exit_code=receipt['exit_code'],
        queue_reason=receipt.get('reason'),finished_UTC=receipt['finished_utc'],wall_seconds=receipt.get('wall_seconds'),
        source_pin_count=len(manifest['source_sha256']),source_archive_join=True,
        controller={key:summary.get(key) for key in ('passed','error','reason','trainer_exit_code','collector_exit_codes','seconds')},
        native_runtime_complete=False,observer_capture_complete=False,common600=None,useful_FLOPs=None,
        ranks=[],counters=[],counter_errors=[],failures=[])
    if summary.get('error'):report['failures'].append(dict(scope='controller',error=summary['error']))
    for rank in range(6):
        for path in sorted(output.glob(f'rank{rank}*failure.json')):
            value=metadata(path);report['failures'].append(dict(scope='rank'+str(rank),path=str(path),
                type=value.get('type'),error=value.get('message') or value.get('error')))
    try:
        require(metadata(output/'launch.json')['plan_sha256'] == AP_digest,'Actual worker2 AP dispatch join')
        results=[metadata(output/f'rank{rank}.json') for rank in range(6)]
        values=[metadata(output/f'rank{rank}.SFT600-observer.json') for rank in range(6)]
        aggregate=metadata(output/'result.json');native=sorted(aggregate['per_rank'],key=lambda row:row['rank'])
        bounds=controller.validate_observer_outputs(output,results,plan)
        start=values[0]['common_start_ns'];ends=[value['observed_end_ns'] for value in values]
        report['native_runtime_complete']=True;report['observer_capture_complete']=bounds['complete600_capture']
        report['common600']=dict(start_ns=start,end_ns=start+600_000_000_000,
            observed_end_ns=None if any(end is None for end in ends) else min(ends),actual_all6_ingress=True,ingress_waits_included=True)
        report['useful_FLOPs']=dict(whole=metric(bounds['whole']['full_six_hardware']),
            per_GPU_whole=[metric(row) for row in bounds['per_GPU_whole']],
            windows=[dict(index=index,full_six=metric(value['full_six_hardware']),per_GPU=[metric(row) for row in value['per_GPU']])
                for index,value in enumerate(bounds['windows'])],nominal_peak_TFLOPS=bounds['nominal_peak_TFLOPS'],
            full_six_peak_TFLOPS=bounds['full_six_peak_TFLOPS'],scope='Original initial Linear/attention estimates and complete VJP. Replay/copies/padding excluded; no interpolation.')
        for rank,value in enumerate(values):
            rows=results[rank]['rows'];events=[row for row in value['records'] if row['completed']]
            witnesses=[(row[marker+'_query'],row[marker+'_record_bracket']) for row in events for marker in ('start','end')]
            report['ranks'].append(dict(rank=rank,UUID=plan['GPU_UUIDs'][rank],native_measured_updates=len(rows)-1,
                ingress=value['ingress'],observed_end_ns=value['observed_end_ns'],capture_complete=value['capture_complete'],
                capture_disabled=value['capture_disabled'],run_failed=value['run_failed'],query_thread_stopped=value['query_thread_stopped'],
                retained_event_count=value['retained_event_count'],query_count=value['query_count'],
                capture_failure_reasons=sorted({row['reason'] for row in value['records'] if row.get('reason')}),
                phase_record_counts=dict(Counter(row['phase'] for row in value['records'])),
                max_completion_width_ns=max((row['end_ns_max']-row['end_ns_min'] for row in events),default=None),
                max_initial_query_delay_ns=max((query['first_query_before_ns']-bracket[1] for query,bracket in witnesses),default=None),
                max_query_gap_ns=max((query['maximum_query_gap_ns'] for query,_ in witnesses),default=None),
                NOT_READY_marker_count=sum(query['not_ready_count'] > 0 for query,_ in witnesses),
                peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in rows),peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in rows),
                warmup_loss=rows[0]['global_loss_contribution'],measured_losses=[row['global_loss_contribution'] for row in rows[1:]],
                gradient_norms=[row['adapter_grad_norm'] for row in rows],warmup_seconds=rows[0]['instrumented_window_seconds'],
                measured_step_seconds=[row['instrumented_window_seconds'] for row in rows[1:]],
                original_measured_loop_energy=native[rank]['measured_loop_energy']))
        report['loss_gradient_diagnostics']=dict(global_warmup_loss=math.fsum(row['warmup_loss'] for row in report['ranks']),
            global_measured_losses=[math.fsum(row['measured_losses'][i] for row in report['ranks']) for i in range(len(report['ranks'][0]['measured_losses']))],
            scope='Original warmup reset and continuous measured trajectory diagnostics; no quality or numerical promotion.')
        for rank in range(6):
            try:report['counters'].append(counter_windows(output/'pm'/f'gpu{rank}',rank,plan['GPU_UUIDs'][rank],start))
            except (ValueError,OSError,KeyError,StopIteration,AssertionError,MemoryError) as error:
                report['counter_errors'].append(dict(gpu=rank,error=str(error) or type(error).__name__,DRAM=None,PCIe=None,whole600=None,minutely=None))
    except (ValueError,OSError,KeyError,TypeError,AssertionError) as error:
        report['failures'].append(dict(scope='native_observer_join',error=str(error) or type(error).__name__))
    report.update(first_failure=report['failures'][0] if report['failures'] else None,
        failure_order='Reader scope order, not chronology.',counter_capture_all6_integrity_passed=len(report['counters']) == 6,
        common600_energy_joules=None,minutely_average_board_watts=None,
        energy_scope='Original perrank loop energy has different boundaries. Existing telemetry has no NVML query brackets; exact common600/minute power and energy remain unknown.',
        numerical_qualified=False,training_quality_qualified=False,performance_gain_qualified=False,
        all6_observer_overhead_qualified=False,ten_minute_target_qualified=False,evidence_sha256=evidence)
    require(not any(name in sys.modules for name in ('torch','transformers','triton','numpy','pynvml')),'No offline framework/hardware API')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.closed is None:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"AP_or_dispatch":false}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43},'CPU43 offline reader only')
        resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(60)
        value=analyze(args.closed)
        if args.output:
            with args.output.open('x') as file:json.dump(value,file,indent=2,allow_nan=False);file.write('\n')
        print(json.dumps({key:value[key] for key in ('queue_exit_code','native_runtime_complete','observer_capture_complete','counter_capture_all6_integrity_passed','first_failure','counter_errors')}))
