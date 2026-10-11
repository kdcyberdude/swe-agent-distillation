"""Read one closed actual contraction screen; never acquire or dispatch a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
LABEL='baseline32k-large-attention-fused-op-numerical-AD102-v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


def read(path):
    if not path.is_absolute() or not path.is_file() or path.stat().st_size>2**20:
        raise ValueError('Closed compact numerical metadata only')
    return json.loads(path.read_text())


def ref(path):
    value=read(path)
    return value,dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def run(destination):
    receipt,receipt_ref=ref(JOB/'receipt.json')
    if receipt['label']!=LABEL or not receipt['finished_utc']:
        raise ValueError('Actual closed root numerical queue receipt required; no polling')
    job,job_ref=ref(JOB/'job.json');launch,launch_ref=ref(JOB/'launch.json')
    output=JOB/'worker'
    if (receipt['command']!=launch['command'] or receipt['command']!=
            [s.replace('{output}',str(output)) for s in job['command']] or
            launch['job_sha256']!=job_ref['sha256'] or launch['source_sha256']!=job['source_sha256']):
        raise ValueError('Actual queued source/PID/command identity')
    packet=HERE/'baseline32k-large-attention-fused-op-numerical-admitted-v1.json'
    plan,plan_ref=ref(packet)
    if job['source_sha256'].get(str(packet))!=plan_ref['sha256']:
        raise ValueError('Actual protected numerical admission identity')
    result=dict(schema='baseline32k_large_fused_KV_closed_numerical_readout_v1',
        closed=True,actual_queue_exit_code=receipt['exit_code'],queue_receipt=receipt_ref,
        finished_UTC=receipt['finished_utc'],wall_seconds=receipt['wall_seconds'],
        root_attempt=plan['root_admission']['attempt_id'],actual_job=job_ref,actual_launch=launch_ref,
        actual_admitted_packet=plan_ref,reserved_gpus=list(range(6)),active_compute_physical_gpu=2,
        GPU_UUID=plan['GPU_UUIDs'][2],SM=[8,9],fixture_manifest=plan['fixture_manifest'],
        native_fixture_provenance=plan['native_capture_readout'],policy=plan['policy'],execution=plan['execution'],
        cases=[],unknown=['Whole attention FW/VJP, full model, training quality and whole600/minute useful MFU',
            'Actual tensor-pipe instruction utilization, register spills, occupancy and measured CUDA launch counts'],
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
        whole_attention_qualified=False,training_speedup=None,useful_MFU=None,
        FP32_oracle_error_certified=False,source_counts_are_profiled_launch_counts=False)
    if (output/'summary.json').is_file():
        summary,summary_ref=ref(output/'summary.json')
        result.update(controller_summary=summary_ref,controller_passed=summary['passed'],
            controller_error=summary.get('error'),actual_worker_exit_code=summary['worker_exit_code'],
            peak_aggregate_RSS_bytes=summary['peak_aggregate_RSS_bytes'],
            peak_incremental_GPU2_MiB=summary['peak_incremental_GPU2_MiB'])
    if (output/'worker.result.json').is_file():
        worker,worker_ref=ref(output/'worker.result.json')
        if (worker['root_attempt']!=result['root_attempt'] or worker['GPU_UUID']!=result['GPU_UUID']
                or worker['fixture_manifest']!=result['fixture_manifest']):
            raise ValueError('Actual fixture/worker attempt join')
        result.update(worker_result=worker_ref,worker_passed=worker['passed'],
            worker_error=worker.get('error'),cleanup_error=worker.get('cleanup_error'))
    for label in ('full256','tail'):
        path=output/(label+'.result.json')
        if not path.is_file():
            result['cases'].append(dict(label=label,status='unknown_missing_result',
                operation_diagnostic_screen_pass=None,steady_speedup_provisional=None));continue
        value,value_ref=ref(path)
        fixture=next(row for row in plan['fixture_records'] if row['label']==label)
        if value['fixture_record']!=fixture or value['policy']!=plan['policy']:
            raise ValueError('Identical represented fixture and preregistered policy')
        rows=value['comparisons'];stats=value['actual_operand_statistics'];timing=value['phase_times']
        native=timing.get('native_timed',[]);candidate=timing.get('candidate_timed',[])
        if len(native)!=len(candidate):raise ValueError('Actual paired timed repetitions')
        diagnostic=all(rows[name][scope]['diagnostic_screen_pass'] for name in ('dK','dV')
            for scope in ('native_to_FP32','candidate_to_FP32'))
        case=dict(label=label,status=value['status'],evidence=value_ref,operation_diagnostic_screen_pass=diagnostic,
            query_rows=fixture['query_end']-fixture['query_start'],keys=fixture['key_end'],dim=512,groups=8,
            nonzero_actual_operand_statistics=stats,nonzero_incoming_proven=stats['incoming']['nonzero']
                and stats['incoming']['norm_FP32']>0,
            native_numerical=timing['native_numerical'],candidate_JIT_and_numerical=timing['candidate_JIT_and_numerical'],
            FP32_reference_and_envelope=timing['FP32_reference_and_error_envelope'],timed_pairs=len(native),
            native_timed=native,candidate_timed=candidate,steady_speedup_provisional=value['VJP_contraction_speedup_provisional'],
            comparisons=rows,peak_reserved_bytes=value['peak_reserved_bytes'],
            native_source_execution_ledger=value['native_actual_ledger'],profiled_CUDA_launch_counts=None,
            numerical_qualified=False,FP32_oracle_error_certified=False,
            error_scope='Identical represented BF16 operands and real incoming gradient. Native and fused each compared to FP32 contraction/error envelope; zeros/cancellations and first32 significant outliers retained in comparisons.')
        if native:
            case.update(native_median_host_seconds=statistics.median(r['host_seconds'] for r in native),
                candidate_median_host_seconds=statistics.median(r['host_seconds'] for r in candidate),
                native_median_CUDA_event_seconds=statistics.median(r['CUDA_event_seconds'] for r in native),
                candidate_median_CUDA_event_seconds=statistics.median(r['CUDA_event_seconds'] for r in candidate))
        result['cases'].append(case)
    result['both_cases_diagnostic_pass']=all(c['operation_diagnostic_screen_pass'] is True for c in result['cases'])
    result['successful_outer_job']=receipt['exit_code']==0
    result['next_decision']=('Only after both diagnostic passes and actual provisional gain: bounded whole-attention FW/inputVJP qualification; whole-model integration remains held.'
        if result['successful_outer_job'] and result.get('controller_passed') is True
            and result.get('worker_passed') is True and result['both_cases_diagnostic_pass']
            and all(c.get('steady_speedup_provisional') is not None
            and c['steady_speedup_provisional']>1 for c in result['cases'])
        else 'Retain rejected/slower/unknown results. Select a narrow earned-fixture grid/tiling or actual SASS/spill/occupancy investigation from these measurements; no whole-model promotion.')
    if all(c['status']=='unknown_missing_result' for c in result['cases']):
        result['next_decision']='No kernel result was earned. Resolve the actual retained-operand ingress failure before numerical/timing or resource conclusions; preserve the failed attempt.'
    if not destination.is_absolute() or destination.parent!=HERE:
        raise ValueError('New local compact readout destination')
    with destination.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(destination),actual_queue_exit_code=receipt['exit_code'],
        both_cases_diagnostic_pass=result['both_cases_diagnostic_pass'],cases=[{k:c.get(k) for k in
            ('label','status','steady_speedup_provisional')} for c in result['cases']])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else:run(args.output)
