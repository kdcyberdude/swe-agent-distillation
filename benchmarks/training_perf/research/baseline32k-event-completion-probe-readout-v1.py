"""Default-off CPU-only reader of one closed actual observer operation probe."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-event-completion-probe-'
LABEL = 'baseline32k-event-completion-loaded-operation-probe-v1'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


def ref(path):
    if not path.is_absolute() or not path.is_file() or path.is_symlink() or path.stat().st_size>2**20:
        raise ValueError('Only bounded actual closed metadata')
    data = path.read_bytes()
    return json.loads(data),dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def run(destination):
    receipt,receipt_ref = ref(JOB/'receipt.json')
    if receipt['label']!=LABEL or not receipt['finished_utc']:
        raise ValueError('Closed actual queued receipt required; no polling')
    spec = importlib.util.spec_from_file_location('closed_completion_worker',HERE/(PREFIX+'worker-v1.py'))
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    operation = worker.operation
    job,job_ref = ref(JOB/'job.json'); launch,launch_ref = ref(JOB/'launch.json')
    plan,plan_ref = ref(worker.AP); prep,prep_ref = ref(worker.PREP)
    worker.validate_plan(prep,plan)
    output = JOB/'worker'
    worker.require(receipt['command']==launch['command']==[s.replace('{output}',str(output)) for s in job['command']]
        and launch['job_sha256']==job_ref['sha256'] and launch['source_sha256']==job['source_sha256']
        and job['source_sha256']==worker.queue_sources(plan)
        and job['source_sha256'].get(str(worker.AP))==plan_ref['sha256']
        and job['label']==LABEL and launch['gpus']==job['gpus']==list(range(6))
        and launch['uuids']==plan['GPU_UUIDs'],'Closed actual root launch/admission/source/UUID join')
    source_checks = {p:worker.sha(p)==digest for p,digest in job['source_sha256'].items()}
    worker.require(all(source_checks.values()),'Actual retained source closure unchanged')
    result = dict(schema='baseline32k_event_completion_probe_closed_readout_v1',closed=True,
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_queue_exit_code=receipt['exit_code'],
        actual_queue_reason=receipt.get('reason'),finished_UTC=receipt['finished_utc'],wall_seconds=receipt['wall_seconds'],
        actual_queue_receipt=receipt_ref,actual_job=job_ref,actual_launch=launch_ref,
        actual_AP=plan_ref,actual_PREP=prep_ref,root_attempt=plan['root_admission']['attempt_id'],
        actual_source_join=True,source_pin_count=len(source_checks),execution=plan['execution'],
        observer_policy=plan['observer_policy'],reserved_gpus=list(range(6)),physical6_excluded=True,
        active_compute_physical_gpu=2,GPU_UUID=plan['GPU_UUIDs'][2],SM=[8,9],cases=[],
        kernel_numerical_requalified=False,training_quality_qualified=False,under_training_clock_qualified=False,
        full600_qualified=False,useful_MFU=None,
        unknown=['Observer progress and overhead during nativeSFT/model/VJP work',
            'Whole600/all6 coverage and actual minute useful FLOPs',
            'Event scope closure for internal side streams in other operations',
            'Observer startup/drain amortization and longer-run repeatability'],
        scope='Separate short completion-envelope/overhead screen on two earned contractions; kernel performance and numerical qualification unchanged.')
    if (output/'summary.json').is_file():
        summary,summary_ref = ref(output/'summary.json')
        result.update(controller_summary=summary_ref,controller_passed=summary['passed'],controller_error=summary.get('error'),
            worker_exit_code=summary['worker_exit_code'],peak_aggregate_RSS_bytes=summary['peak_aggregate_RSS_bytes'],
            peak_incremental_GPU2_MiB=summary['peak_incremental_GPU2_MiB'])
    completed = {}
    if (output/'worker.result.json').is_file():
        value,value_ref = ref(output/'worker.result.json'); child,child_ref = ref(output/'worker.launch.json')
        worker.identity_gate(plan,output,child,launch,job,value['PID'],child['controller_pid'],child['command'],launch['boot_id'])
        worker.require(value['PID']==child['pid'] and value['root_attempt']==result['root_attempt']
            and value['GPU_UUID']==result['GPU_UUID'] and value['physical_gpu']==2
            and value['execution']==plan['execution'] and value['fixture_manifest']==plan['fixture_manifest'],
            'Actual worker PID/attempt/device/fixture/execution join')
        result.update(worker_result=value_ref,child_launch=child_ref,actual_worker_join=True,worker_passed=value['passed'],
            worker_error=value.get('error'),cleanup_error=value.get('cleanup_error'))
        completed = {r['label']:r for r in value['completed_cases']}
    all_handles = set()
    for label in ('full256','tail'):
        path = output/(label+'.result.json')
        if not path.is_file():
            result['cases'].append(dict(label=label,screen_pass=None,status='unknown_missing_result'));continue
        value,value_ref = ref(path)
        fixture = next(row for row in plan['fixture_records'] if row['label']==label)
        worker.require(value['fixture_record']==fixture and value['case_role']==plan['case_roles'][label]
            and value['policy']==plan['policy'] and value['observer_policy']==plan['observer_policy']
            and completed[label]['path']==str(path) and completed[label]['sha256']==value_ref['sha256'],
            'Actual unchanged case/declared policy/result digest')
        families = {}
        for family in operation.FAMILIES:
            actual = value['families'][family]; pairs = actual.get('pairs',[]); markers=[]
            clock_ok = bool(pairs); end_not_ready=False; host_ratios=[]; cuda_ratios=[]
            for ordinal,pair in enumerate(pairs):
                worker.require(pair['order']==(['control','observer'] if ordinal%2==0 else ['observer','control']),
                    'Actual alternating matched order')
                for mode in ('control','observer'):
                    batch = pair[mode]
                    worker.require(batch['mode']==mode and batch['fences_per_batch']==2 and batch['added_CUDA_fences']==0
                        and batch['original_post_fence_before_ns']<=batch['original_post_fence_after_ns']
                        and all(math.isfinite(batch[k]) and batch[k]>0 for k in ('host_seconds','CUDA_event_seconds','whole_lifecycle_seconds')),
                        'Same actual workload/fences and finite original timing')
                capture = pair['observer']; clock_ok &= capture['observer_stopped'] and capture['same_stream_order_identity_verified']
                clock_ok &= len(capture['marker_results'])==2
                for marker in capture['marker_results']:
                    row = marker['completion_envelope']; queries=marker['actual_query_witnesses']
                    assessed = operation.assess_marker(row,queries,marker['query_wrapper_overflow'])
                    worker.require(all(assessed[k]==marker[k] for k in assessed),'Independently recomputed marker acceptance')
                    metadata=row['metadata']; handle=metadata['handle']
                    worker.require(metadata['family']==family and metadata['generation']==1 and handle not in all_handles,
                        'Actual fresh retained event identity; no observed handle reuse')
                    all_handles.add(handle)
                    clock_ok &= assessed['passed']
                    if metadata['marker']=='end':end_not_ready |= assessed['not_ready_observed']
                    markers.append(dict(pair=ordinal,marker=metadata['marker'],handle=handle,stream=metadata['stream'],device=metadata['device'],
                        passed=assessed['passed'],reasons=assessed['reasons'],initial_query_latency_ns=assessed['initial_query_latency_ns'],
                        maximum_query_gap_ns=assessed['actual_maximum_query_gap_ns'],completion_width_ns=assessed['completion_width_ns'],
                        completion_lower_ns=row['completion_lower_ns'],completion_upper_ns=row['completion_upper_ns'],
                        not_ready_observed=assessed['not_ready_observed'],query_count=len(queries),query_overflow=marker['query_wrapper_overflow'],error=row['error']))
                host_ratios.append(capture['host_seconds']/pair['control']['host_seconds'])
                cuda_ratios.append(capture['CUDA_event_seconds']/pair['control']['CUDA_event_seconds'])
            host = statistics.median(host_ratios) if pairs else None
            cuda = statistics.median(cuda_ratios) if pairs else None
            overhead_ok = bool(pairs) and host<=plan['observer_policy']['median_host_overhead_ratio_max'] and cuda<=plan['observer_policy']['median_CUDA_overhead_ratio_max'] and max(host_ratios+cuda_ratios)<=plan['observer_policy']['maximum_pair_overhead_ratio_max']
            passed = clock_ok and end_not_ready and overhead_ok and len(pairs)==plan['observer_policy']['repeats']
            worker.require(passed==actual['screen_pass'] and (clock_ok and end_not_ready)==actual['clock_screen_pass']
                and overhead_ok==actual['overhead_screen_pass'],'Independently recomputed family clock/overhead gates')
            families[family] = dict(screen_pass=passed,clock_screen_pass=clock_ok and end_not_ready,overhead_screen_pass=overhead_ok,
                timed_pairs=len(pairs),median_host_overhead_ratio=host,median_CUDA_overhead_ratio=cuda,
                actual_host_overhead_ratios=host_ratios,actual_CUDA_overhead_ratios=cuda_ratios,
                end_not_ready_witness_observed=end_not_ready,markers=markers,
                lifecycle_times=[dict(control=p['control']['whole_lifecycle_seconds'],observer=p['observer']['whole_lifecycle_seconds']) for p in pairs])
        case_pass=all(f['screen_pass'] for f in families.values())
        worker.require(case_pass==value['observer_screen_pass'],'Actual case gate recomputation')
        result['cases'].append(dict(label=label,case_role=value['case_role'],screen_pass=case_pass,evidence=value_ref,
            peak_reserved_bytes=value['peak_reserved_bytes'],actual_operand_statistics=value['actual_operand_statistics'],families=families))
    result['operation_observer_screen_pass'] = all(c['screen_pass'] is True for c in result['cases'])
    result['passed'] = receipt['exit_code']==0 and result.get('controller_passed') is True and result.get('worker_passed') is True and not result.get('cleanup_error') and result['operation_observer_screen_pass']
    result['next_decision'] = ('Short operation-only completion bounds and overhead screen earned; prepare a separate matched nativeSFT loaded integration before600 qualification.'
        if result['passed'] else 'Preserve failed/unknown gates and original thresholds; resolve first retained failure before expanding scope.')
    if not destination.is_absolute() or destination.parent!=HERE or destination.name!=PREFIX+'actual-readout-v1.json':
        raise ValueError('Exact new owned immutable readout path')
    with destination.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(destination),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),passed=result['passed'],
        actual_queue_exit_code=receipt['exit_code'],observed_event_markers=len(all_handles))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}')
    else:run(args.output)
