"""Close both passive native actor timings using the frozen lifecycle validator."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time

H = Path(__file__).resolve().parent
OLD = H/'e2b-grpo-native-M2-readout-resume-20261011-reader-v1.py'
OLD_SHA = 'b7150ab5574fa00d0e5ab85fdf977eb3284d8d2bf491971fcaf0b55095599688'
OUT = 'e2b-grpo-native-M2-passive-readout-resume-20261011-'
PREP_SHA = '26f405797e41307309d12452ccc562eefef50b7c4366ef6943249bd5dc470538'
PROVIDER_SHA = 'b6aa15d509a59bf9669b3d7a5b7cde1761c107077d5cda2d5932ee363a8fde57'
REVIEW = 'e2b-grpo-native-M2-passive-review-resume-20261011-'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def interval_gate(interval, mode):
    require(interval['schema'] == 'e2b_native_pair_host_API_interval_v1'
            and interval['request_schedule'] == mode and interval['actor_startup_included'] is False
            and interval['GPU_device_interval'] is False and interval['energy_measured'] is False,
            'Exact host API interval scope')
    rows = interval['request_intervals']
    require(len(rows) == 2 and [r['K6_index'] for r in rows] == [0,1]
            and [r['seed'] for r in rows] == [731731,731732]
            and all(type(r[k]) is int for r in rows for k in
                    ('start_monotonic_ns','end_monotonic_ns','wall_ns'))
            and all(r['end_monotonic_ns'] > r['start_monotonic_ns']
                    and r['wall_ns'] == r['end_monotonic_ns']-r['start_monotonic_ns'] for r in rows),
            'Positive original request intervals')
    start = min(r['start_monotonic_ns'] for r in rows)
    end = max(r['end_monotonic_ns'] for r in rows)
    summed = sum(r['wall_ns'] for r in rows)
    overlap = max(0,min(r['end_monotonic_ns'] for r in rows)-max(r['start_monotonic_ns'] for r in rows))
    union = summed-overlap
    require(interval['start_monotonic_ns'] == start and interval['end_monotonic_ns'] == end
            and interval['wall_ns'] == end-start and interval['wall_seconds'] == (end-start)/1e9
            and interval['sum_request_wall_ns'] == summed and interval['request_overlap_ns'] == overlap
            and interval['request_union_ns'] == union and interval['within_pair_host_gap_ns'] == end-start-union
            and 0 < union <= end-start and (overlap == 0 if mode == 'serial' else overlap > 0),
            'Independent pair interval arithmetic and actual schedule overlap')
    return interval


def close(reads, receipt, actor, admitted, head, resident, report, witness, rows, queue, mode):
    require(admitted['observer_mode'] == 'passive_host_metadata' and admitted['request_schedule'] == mode
            and report['schema'] == 'e2b_original_K6_native_M2_passive_request_readout_v1'
            and report['request_schedule'] == mode and report['diagnostic_prerequisite'] == admitted['diagnostic_prerequisite'],
            'Same admitted passive provider and exact mode')
    diagnostic = reads.pinned(report['diagnostic_prerequisite'])
    ctl_path = H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-controller-v1.py'
    ns = dict(__name__='_passive_prerequisite', __file__=str(ctl_path))
    exec(compile(reads.raw(ctl_path), str(ctl_path), 'exec'), ns)
    ns['diagnostic_gate'](diagnostic,report['diagnostic_prerequisite'],reads.pinned(diagnostic['request_readout']))
    interval = interval_gate(report['request_interval'], mode)
    simultaneous = sum(len(c['rows']) == 2 and all(r['decode'] and not r['discard'] for r in c['rows'])
                       for c in witness['calls'])
    tokens = [len(t['token_ids']) for t in report['native_terminals']]
    require(all(0 < count <= 512 for count in tokens), 'Actual bounded generated token counts')
    return dict(mode=mode, passed=True, C0_exit_code=0, completed_utc=receipt['finished_utc'],
        source_preparation=admitted['source_preparation'], provider_sha256=PROVIDER_SHA,
        admitted_plan=reads.refs[str(H/('e2b-grpo-native-M2-passive-'+mode+'-root-resume-20261011-plan-v2.json'))],
        native_geometry=head['native_M2'], resident_adapter_sha256=resident['adapter_sha256'],
        native_head={k:head[k] for k in ('realized_head_dtype','realized_soft_cap','realized_scale','head_weight_dtype','head_weight_shape')},
        request_interval=interval, completion_tokens=tokens, total_completion_tokens=sum(tokens),
        generated_tokens_per_API_pair_second=sum(tokens)/interval['wall_seconds'],
        native_sampler_calls=len(witness['calls']), simultaneous_committed_two_row_decode_calls=simultaneous,
        request_contract=[dict(K6_index=r['K6_index'],seed=r['seed'],request_render_sha256=r['request_render_sha256']) for r in rows],
        diagnostic_prerequisite=report['diagnostic_prerequisite'], owned_cleanup_complete=True,
        leases_released_at_readout=True, fresh_queue_snapshot=queue, owned_processes=actor['stopped_owned_processes'],
        request_readout=reads.refs[str(Path(reads.root_job)/'worker/M2.requests.json')], evidence=reads.refs,
        metadata_source_bytes=reads.bytes, startup_seconds=actor['startup_seconds'], worker_wall_seconds=actor['worker_wall_seconds'])


def lifecycle(mode):
    raw = OLD.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == OLD_SHA, 'Exact retained lifecycle readout source')
    before = raw.decode(); code = before
    neutral_start = before.index('    for request in witness[\'requests\']:\n')
    neutral_end = before.index('    stopped = actor[\'stopped_owned_processes\']', neutral_start)
    return_start = before.index('    return dict(schema=\'e2b_original_K6_native_M2_root_diagnostic_qualification_v1\'')
    return_end = before.index('\n\n\ndef main():', return_start)
    seams = [
        ("path.is_relative_to(H) or path.is_relative_to(J)",
         "path.is_relative_to(H) or path.is_relative_to(J) or path == ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_original_K6_native_M2_eager_screen_resume_20261011_gpu0_v1/worker/M2.requests.json'"),
        ("prep['source_count'] == 147", "prep['source_count'] == 165"),
        ("H/(P+'plan-v1.json')", "H/(P+'plan-v2.json')"),
        ("H/(Q+'preparation-v1.json')", "H/(Q+'preparation-v2.json')"),
        ("H/(P+suffix)", "H/(REVIEW+suffix)"),
        ("H/(Q+'worker-v1.py')", "H/(Q+'worker-v2.py')"),
        ("decision['native_M2_progress_screen_passed'] is True, 'Independent original native validator'",
         "decision['native_M2_progress_screen_passed'] is (MODE == 'concurrent'), 'Independent passive native validator'"),
        (before[neutral_start:neutral_end], ''),
        (before[return_start:return_end],
         '    return _close(reads,receipt,actor,admitted,head,resident,report,witness,rows,queue,MODE)')]
    for old,new in seams:
        require(code.count(old) == 1, 'Single retained lifecycle seam')
        code = code.replace(old,new,1)
    # The removed diagnostic loop is covered by the separately earned prerequisite;
    # the unchanged passive controller validates every native commit/terminal row.
    ns = dict(__name__='_retained_passive_'+mode,__file__=str(OLD),REVIEW=REVIEW,MODE=mode,_close=close)
    exec(compile(code,str(OLD)+':passive_successor','exec'),ns)
    ns.update(Q='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-',
              P='e2b-grpo-native-M2-passive-'+mode+'-root-resume-20261011-',
              PREP_SHA=PREP_SHA,PROVIDER_SHA=PROVIDER_SHA,
              LABEL='e2b_grpo_original_K6_passive_native_'+mode+'_timing_resume_20261011_gpu0_v2')
    ns['J'] = ns['ROOT']/'benchmarks/results/training_perf/gpu_queue/jobs'/ns['LABEL']
    reads = ns['Reads'](); reads.root_job = ns['J']
    return ns['run'](reads)


def main():
    if os.sys.argv[1:] != ['--read']:
        print('{"default_off":true,"actual_reads":0}'); return
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),
            'CPU46/thread1/empty CUDA resource scope')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2); started=time.monotonic()
    serial = lifecycle('serial'); concurrent = lifecycle('concurrent')
    require(all(serial[k] == concurrent[k] for k in ('source_preparation','provider_sha256','resident_adapter_sha256',
            'native_head','request_contract','diagnostic_prerequisite')),
            'Exact matching workload/precision/objective/configuration scope')
    result = dict(schema='e2b_native_passive_original_pair_root_readout_v1',passed=True,
        refreshed_utc=datetime.now(timezone.utc).isoformat(),arms=dict(serial=serial,concurrent=concurrent),
        descriptive_API_pair_time_ratio=serial['request_interval']['wall_seconds']/concurrent['request_interval']['wall_seconds'],
        completion_lengths_equal=serial['completion_tokens'] == concurrent['completion_tokens'],
        scope='Two original first ACTING calls only; observed lengths retained. API timing excludes actor startup and cleanup. No tools, grading, learner update, actor reload or full cycle.',
        qualification=dict(numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
            complete_cycle_qualified=False,time_to_equivalent_quality_qualified=False,performance_best_qualified=False),
        MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,
        resources=dict(CPU=46,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    output=H/(OUT+'report-v1.json')
    with output.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    output.chmod(0o444)
    print(json.dumps({k:result[k] for k in ('passed','descriptive_API_pair_time_ratio','completion_lengths_equal','qualification','resources')}))


if __name__ == '__main__': main()
