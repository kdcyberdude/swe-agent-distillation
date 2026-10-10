"""One authorized metadata/source pass; no framework, tensors or trace reads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-CUDA-graph-resume-20261010-'
JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
LIMIT = 64 * 2**20
COMPLETE = 'ACTUAL_GENERIC_GLOBAL_GRAPH_OPERATION_COMPLETE_ALL_QUALIFICATION_HELD'
LEDGER = dict(forward_mm=72, backward_mm=864, FP32_output_mm=936,
    BF16_input_mm=936, analytic_one_key_rows=96, KV_group_adds=336, outer_KV_adds=48)
CACHE = {}
PINS = {}
GATES = []


def gate(name, ok, detail=None):
    GATES.append(dict(name=name, passed=bool(ok), detail=detail))
    return bool(ok)


def read(path, *, source=False):
    path = Path(path).resolve()
    if path not in CACHE:
        if source and path.suffix not in ('.py', '.pyi', '.json', '.md'):
            raise ValueError('No binary/payload source reads: ' + str(path))
        if path.stat().st_size > 16 * 2**20:
            raise ValueError('Per-file16MiB cap')
        body = path.read_bytes()
        if sum(len(v) for v in CACHE.values()) + len(body) > LIMIT:
            raise ValueError('Source/archive/metadata64MiB cap')
        CACHE[path] = body
        PINS[str(path)] = dict(path=str(path), bytes=len(body),
            sha256=hashlib.sha256(body).hexdigest())
    return CACHE[path]


def data(path):
    return json.loads(read(path))


def pinned(pin, name):
    read(pin['path'])
    observed = PINS[str(Path(pin['path']).resolve())]
    gate(name, observed['sha256'] == pin['sha256']
        and observed['bytes'] == pin['bytes'], observed)
    return data(pin['path'])


def run():
    began = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or set(os.sched_getaffinity(0)) != {45}:
        raise ValueError('CPU45/empty CVD only')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError('Math threads1')
    output = HERE / (PREFIX + 'readout-actual-v1.json')
    decision = HERE / (PREFIX + 'decision-v1.md')
    if output.exists() or decision.exists():
        raise ValueError('Immutable actual output already exists')
    labels = {card: f'sft31_current_attention_CUDA_graph_global_resume_20261010_gpu{card}_v2'
        for card in (0, 3)}
    if not all((JOBS / label / 'receipt.json').is_file() for label in labels.values()):
        raise ValueError('Both C0 terminal receipts required before the single actual pass')
    root_path = HERE / (PREFIX + 'root-actual-admission-v2.json')
    root = data(root_path)
    gate('root_actual_admission', root.get('passed') is True)
    review = pinned(root['root_review'], 'root_source_review_pin')
    gate('root_source_review_passed', review.get('source_review_passed') is True)
    read(__file__, source=True)
    arms = []
    for card, label in labels.items():
        arm_root = next(a for a in root['arms'] if a['GPU'] == card)
        plan = pinned(arm_root['AP'], f'gpu{card}_AP_pin')
        manifest = pinned(arm_root['MF'], f'gpu{card}_MF_pin')
        gate(f'gpu{card}_actual_admissions', arm_root['actual_worker_admission_passed']
            and arm_root['actual_queue_validate_passed'] and arm_root['job_label'] == label)
        prep = data(HERE / (PREFIX + f'prepare-gpu{card}-v2.json'))
        gate(f'gpu{card}_protected_AP', prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed']
            and set(plan) == set(prep) | {'root_source_admission'}
            and all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')))
        pinned(plan['root_source_admission'], f'gpu{card}_plan_root_review')
        gate(f'gpu{card}_review_source_map', review['reviewed_source_sha256'] == plan['source_sha256'])
        directory = JOBS / label
        job = data(directory / 'job.json')
        launch = data(directory / 'launch.json')
        receipt = data(directory / 'receipt.json')
        gate(f'gpu{card}_MF_job', job == manifest)
        gate(f'gpu{card}_job_namespace', job['label'] == label and job['gpus'] == [card]
            and job['kind'] == 'diagnostic' and job['cpu_threads'] == 1
            and job['worker_threads'] == 1 and job['max_ram_gib'] == 4
            and job['timeout_seconds'] == 75 and bool(job['decision']))
        gate(f'gpu{card}_launch_sources', launch['source_sha256'] == manifest['source_sha256'])
        env = launch['environment']
        gate(f'gpu{card}_UUID_workspace_threads', env.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID']
            and env.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and all(env.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')))
        source_rows = []
        for path, digest in manifest['source_sha256'].items():
            read(path, source=True)
            pin = PINS[str(Path(path).resolve())]
            archive = directory / 'sources' / digest
            read(archive)
            archived = PINS[str(archive.resolve())]
            ok = pin['sha256'] == digest == archived['sha256'] and pin['bytes'] == archived['bytes']
            gate(f'gpu{card}_source_archive:{path}', ok)
            source_rows.append(dict(current=pin, archive=archived, passed=ok))
        gate(f'gpu{card}_AP_sources_in_MF', all(manifest['source_sha256'].get(k) == v
            for k, v in plan['source_sha256'].items()))
        original = pinned(plan['original_reference_AP'], f'gpu{card}_original_reference_AP_metadata')
        producer = pinned(plan['retained_reference_producer'], f'gpu{card}_reference_producer_metadata')
        provenance = pinned(plan['capture_provenance'], f'gpu{card}_capture_provenance_metadata')
        gate(f'gpu{card}_original_reference_contract', original['capture_join']['metadata']['global'] == plan['metadata']['global']
            and original['numerical_policy'] == plan['reference_numerical_policy']
            and producer['owned_allocator_cleanup_pass'] and producer['numerical_qualified'] is False
            and next(c['reference'] for c in producer['cases'] if c['kind'] == 'global') == plan['retained_references']['global']
            and provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'])
        meta = pinned(plan['metadata']['global'], f'gpu{card}_fixture_descriptor_pin')
        gate(f'gpu{card}_fixture_geometry', meta['tensors']['Q']['shape'] == [1,32,1924,512]
            and meta['tensors']['K']['shape'] == meta['tensors']['V']['shape'] == [1,4,1924,512]
            and meta['tensors']['gO']['shape'] == [1,1924,32,512])
        report_path = directory / 'worker/graph-screen.json'
        report = data(report_path) if report_path.exists() else {}
        c0 = receipt.get('exit_code') == 0 and not receipt.get('timed_out') and receipt.get('reason') == 'completed'
        gate(f'gpu{card}_C0', c0, receipt)
        gate(f'gpu{card}_complete', report.get('status') == COMPLETE and not report.get('primary_error'))
        gate(f'gpu{card}_strict_cleanup', report.get('flags_restored') is True
            and report.get('owned_allocator_cleanup_pass') is True
            and not report.get('secondary_cleanup_errors') and report.get('final_allocator_bytes') == 0)
        gate(f'gpu{card}_lease_FDs', len(report.get('lease_FDs', [])) == 2)
        owner = report.get('graph_owner', {})
        gate(f'gpu{card}_owner_accounting', all(owner.get(k) == v for k, v in plan['expected_owner_complete_report'].items()))
        gate(f'gpu{card}_ordinary_mm_scope', owner.get('Python_mm_ledger') == LEDGER
            and report.get('full_diagnostic_operations') == 2 and report.get('setup_complete_operations') == 2
            and report.get('graph_repeatability_tested') is False and report.get('FP64_contractions') == 0
            and report.get('references_computed') == 0)
        setup = report.get('setup', {})
        gate(f'gpu{card}_setup_scope', setup.get('ordinary_core_complete_operations') == 2
            and setup.get('capture_API_calls') == 2 and setup.get('graph_replay_API_calls') == 0
            and setup.get('Python_mm_ledger') == {k:2*v//3 for k,v in LEDGER.items()}
            and setup.get('hidden_capture_sync_and_cache_clearing_counted') is True
            and setup.get('independent_graph_pools') is True)
        gate(f'gpu{card}_runtime_payload_hash_accounting_only', report.get('runtime_payload_hash_logical_bytes')
            == plan['cost']['runtime_retained_payload_hash_logical_bytes'])
        gate(f'gpu{card}_fit_worker_caps', report.get('peak_allocator_bytes', 2**63) <= 4*2**30
            and report.get('whole_worker_seconds', 2**63) <= 60 and receipt.get('wall_seconds', 2**63) <= 75)
        metrics = report.get('metrics', {})
        screens = []
        for name in ('Y','gQ','gK','gV'):
            for kind in ('eager','graph'):
                screen = metrics.get(name, {}).get(kind + '_predeclared_BF16_precision_screen', {})
                ok = screen.get('passed') is True and screen.get('finite') is True and all(screen.get(k) == 0
                    for k in ('coordinate_failures','row_failures','exact_zero_row_failures'))
                gate(f'gpu{card}_{kind}_{name}_unchanged_precision_policy', ok)
                screens.append(dict(output=name, kind=kind, metrics=screen, passed=ok))
        for kind in ('eager_control','graph_replay'):
            timing = report.get(kind, {})
            gate(f'gpu{card}_{kind}_copy_event_contract', timing.get('copied_tensor_lengths_bytes') == 362512384
                and timing.get('owned_output_copies') is True and timing.get('producer_replay_copy_consumer_event_join') is True
                and timing.get('graph_replay_API_calls') == (2 if kind == 'graph_replay' else 0))
            gate(f'gpu{card}_{kind}_Python_mm_ledger', timing.get('Python_mm_ledger_after') == LEDGER
                and timing.get('Python_mm_ledger_before') == (LEDGER if kind == 'graph_replay'
                    else {k:2*v//3 for k,v in LEDGER.items()}))
        worker_files = [dict(path=str(p), bytes=p.stat().st_size) for p in (directory/'worker').iterdir() if p.is_file()]
        gate(f'gpu{card}_artifact_cap_STAT_only', sum(p['bytes'] for p in worker_files) <= 64*2**20)
        arms.append(dict(GPU=card, UUID=plan['GPU']['UUID'], job_label=label, AP=arm_root['AP'], MF=arm_root['MF'],
            C0=receipt, launch=launch, source_archive_closure=source_rows,
            source_enforced_runtime_UUID_and_architecture_guard=report.get('status') == COMPLETE,
            separate_observed_runtime_properties=None, fixture_descriptor=plan['metadata']['global'],
            independent_reference_contract=plan['retained_references']['global'],
            original_reference_policy=plan['reference_numerical_policy'], numerical_policy=plan['precision_numerical_policy'],
            report_pin=PINS.get(str(report_path.resolve())), report=report, numerical_screens=screens,
            pair_diagnostics_only={n:metrics.get(n,{}).get('eager_vs_graph') for n in ('Y','gQ','gK','gV')},
            artifacts_STAT_only=worker_files))
    result = dict(schema='CUDA_graph_V2_actual_metadata_source_readout_v1', passed=all(g['passed'] for g in GATES),
        root_actual_admission=PINS[str(root_path)], root_source_review=root['root_review'], arms=arms, gates=GATES,
        qualification={k:False for k in ('learner','pilot','training_quality','controlled_gain','sustained_25pct_600s','graph_repeatability')},
        scope='Retained global T1924 eager/graph diagnostics only; actual numerical screens are observations, no automatic promotion.',
        timing_scope='Separate warm/capture setup; eager/replay CUDA events include mandatory input and owned output copies. Replay is profiled; eager is not. CPU marker GPU intersections are asynchronous enqueue attribution, not full phase or GPU-idle measurements.',
        holds=['Single replay does not test graph repeatability.', 'No matched unprofiled control/graph timing or full learner/sustained/quality result.',
            'Actual board incremental peak/host peak are enforced by worker/queue guards but not retained as sampled peaks.',
            'No arrays/reference/trace reread; missing diagnostics remain unknown.'],
        read_accounting=dict(unique_read_files=len(CACHE), logical_read_bytes=sum(len(v) for v in CACHE.values()),
            max_file_bytes=max(map(len,CACHE.values())), cache_reuses_prevent_duplicate_reads=True,
            source_archive_metadata_limit_bytes=LIMIT, wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, CPU=45,math_threads=1,CVD='',
            framework_GPU_payload_reference_array_trace_binary_reads=False), input_pins=list(PINS.values()))
    body = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if len(body.encode()) > 2*2**20:
        raise ValueError('Actual report2MiB cap')
    with output.open('x') as stream:
        stream.write(body)
    lines = ['The two retained global graph diagnostics '+('passed' if result['passed'] else 'remain held')+' the joined metadata/source gates. No learner, controlled-gain, repeatability or sustained qualification is promoted.', '']
    for arm in arms:
        r = arm['report']
        lines.append('GPU'+str(arm['GPU'])+': C0 exit '+str(arm['C0'].get('exit_code'))+', status '+str(r.get('status'))+'.')
        lines.append('Setup host seconds: '+str(r.get('setup',{}).get('host_seconds'))+'. Eager/replay host seconds: '+str(r.get('eager_control',{}).get('host_seconds'))+' / '+str(r.get('graph_replay',{}).get('host_seconds'))+'.')
        lines.append('Copy-inclusive CUDA events: eager '+json.dumps(r.get('eager_control',{}).get('CUDA_event_seconds'))+'; replay '+json.dumps(r.get('graph_replay',{}).get('CUDA_event_seconds'))+'.')
        lines.append('Allocator peak '+str(r.get('peak_allocator_bytes'))+' B; cleanup '+str(r.get('owned_allocator_cleanup_pass'))+'.')
        lines.append('')
    failed = [g['name'] for g in GATES if not g['passed']]
    lines += ['Failed gates: '+json.dumps(failed)+'.', '',
        'Warm/capture setup and ordinary Python ledger (936 mm) are separate from two graph replay API calls; graph kernel replay count is unknown. Eight strict flag regions must restore. Eager/graph pair metrics are diagnostics; sixteen unchanged BF16 reference screens are assessed independently.', '',
        'Replay alone was profiled. Event totals include mandatory input/output copies; asynchronous CPU marker intersections cannot establish complete GPU phase time, idle time or removable cost. Board energy is scoped to the profiled replay observer interval. Historical timings and this unequal observation scope do not establish controlled gain.', '',
        'No retry, reference recomputation, payload/array/trace/binary read or GPU/framework call was performed. Root retains qualification/integration authority.', '',
        '[Exact receipts, distributions/outliers, source/archive pins and accounting]('+str(output)+').']
    with decision.open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    for path in (output,decision):
        b=path.read_bytes()
        print(json.dumps(dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())))
    print(json.dumps(dict(passed=result['passed'],failed_gates=failed,read_accounting=result['read_accounting'])))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:
        run()
    else:
        print('{"default_off":true,"framework_GPU_calls":0,"payload_reads":0}')
