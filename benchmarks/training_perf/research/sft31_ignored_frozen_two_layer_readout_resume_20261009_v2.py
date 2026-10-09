"""Source/lease/device/owner gates and original numeric assessment; no Torch."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'sft31-ignored-frozen-two-layer-resume-20261009-'
GPU_PREP = HERE / (STEM + 'preparation-v2.json')
GPU_AP = HERE / (STEM + 'admitted-plan-v2.json')
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_ignored_frozen_two_layer_resume_20261009_v2'
CPU_PREP = HERE / (STEM + 'CPU-readout-proposal-v2.json')
CPU_AP = HERE / (STEM + 'CPU-readout-admitted-plan-v2.json')


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    require(Path(path).stat().st_size <= 8 * 2**20, 'Bounded metadata8MiB')
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def stat(path):
    s = Path(path).stat(); return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def producer():
    prep, ap, job, launch, receipt = [read(p) for p in [GPU_PREP, GPU_AP, JOB / 'job.json', JOB / 'launch.json', JOB / 'receipt.json']]
    require(set(ap) == set(prep) | {'root_source_admission'} and ap['default_off'] is False and ap['dispatch_allowed'] is True, 'GPU root admission')
    require(all(ap[k] == v for k, v in prep.items() if k not in ('source_sha256', 'default_off', 'dispatch_allowed')), 'Protected original fixtures/numerical/caps')
    review = ap['root_source_admission']
    require(ap['source_sha256'] == {**prep['source_sha256'], str(GPU_PREP): sha(GPU_PREP), review['path']: review['sha256']}, 'GPU AP source closure')
    require(job['source_sha256'] == {**ap['source_sha256'], str(GPU_AP): sha(GPU_AP)} == launch['source_sha256'], 'GPU exact queued/launch sources')
    for path, digest in job['source_sha256'].items():
        require(sha(JOB / 'sources' / digest) == digest, 'Actual archived source identity')
    expected = [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'sft31_ignored_frozen_two_layer_worker_resume_20261009_v2.py'),
                '--run', '--plan', str(GPU_AP), '--output', '{output}']
    require(job['command'] == expected and job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'All6 original resource/command scope')
    command = [x.replace('{output}', str(JOB / 'worker')) for x in expected]
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['command'] == launch['command'] == command, 'Actual CLOSED0 complete producer')
    require(job['cpu_threads'] == 18 and job['worker_threads'] == 3 and job['max_ram_gib'] == 48
            and job['timeout_seconds'] == 300 and job['max_gpu_memory_mib'] == {str(i): 8192 for i in range(6)}
            and len(launch['cores']) == 18 and len(launch['uuids']) == 6, 'Original admitted bounded resources')
    return prep, job, launch, receipt


def make_proposal():
    prep, job, launch, receipt = producer()
    metadata = [JOB / n for n in ['job.json', 'launch.json', 'receipt.json']]
    metadata += [JOB / 'worker' / 'plan.json', JOB / 'worker' / 'comparison.json']
    for mode in ('control', 'candidate'):
        metadata += [JOB / 'worker' / mode / 'config.json']
        metadata += [JOB / 'worker' / mode / f'rank{r}.{k}.json' for r in range(6) for k in ('boot', 'result')]
        metadata += [JOB / 'worker' / mode / f'rank{r}.startup-{phase}.json' for r in range(6)
                     for phase in ('pre_framework', 'pre_cuda', 'post_cuda', 'pre_nccl', 'post_nccl')]
    arrays = [JOB / 'worker' / mode / f'rank{r}.case{case}.safetensors'
              for mode in ('control', 'candidate') for r in range(6) for case in range(2)]
    require(sum(p.stat().st_size for p in arrays) <= 2**30, 'Original retained subset payload<=1GiB')
    sources = {**job['source_sha256'], str(Path(__file__).resolve()): sha(__file__)}
    sources.update({str(p): sha(p) for p in metadata})
    proposal = {'schema': 'held_actual_two_layer_CPU_readout_v1', 'default_off': True, 'dispatch_allowed': False,
        'source_sha256': sources, 'metadata': [str(p) for p in metadata],
        'arrays': {str(p): stat(p) for p in arrays},
        'resources': {'CPU': 1, 'math_threads': 1, 'AS_bytes': 256 * 2**20, 'RSS_bytes': 256 * 2**20,
            'inner_seconds': 110, 'outer_seconds': 120, 'payload_bytes': 2**30, 'metadata_file_bytes': 8 * 2**20},
        'cost_decision': 'One bounded <=1GiB raw-payload hash pass, metadata/archive checks only. Reuse source-exact producer full-array numerical metrics; no tensor import/reference recalculation. Keep original failed owner gate distinct from new actual device/ownership and numerical result.'}
    write(CPU_PREP, proposal)
    manifest = {'label': 'sft31_ignored_frozen_two_layer_CPU_readout_resume_20261009_v2', 'kind': 'cpu', 'gpus': [],
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()), '--run', '--plan', str(CPU_AP), '--output', '{output}'],
        'cpu_threads': 1, 'worker_threads': 1, 'max_ram_gib': .5, 'timeout_seconds': 120,
        'default_off': True, 'dispatch_allowed': False, 'diagnostic_timing': True,
        'source_sha256': {**sources, str(CPU_PREP): sha(CPU_PREP)}, 'decision': proposal['cost_decision'],
        'hold_reason': 'Root CPU admission/allocation after actual producerC0; no subagent dispatch.'}
    mf = HERE / (STEM + 'CPU-readout-manifest-v2.json'); write(mf, manifest)
    print(json.dumps({'proposal': str(CPU_PREP), 'sha256': sha(CPU_PREP), 'manifest': str(mf), 'manifest_sha256': sha(mf)}))


def run(plan_path, output):
    require(plan_path == CPU_AP and len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'Exact CPU-only source readout')
    resource.setrlimit(resource.RLIMIT_AS, (256 * 2**20, 256 * 2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s'))); signal.alarm(110)
    start = time.monotonic(); prep, ap = read(CPU_PREP), read(CPU_AP)
    require(set(ap) == set(prep) | {'root_source_admission'} and ap['default_off'] is False and ap['dispatch_allowed'] is True, 'Root CPU admission')
    require(all(ap[k] == v for k, v in prep.items() if k not in ('source_sha256', 'default_off', 'dispatch_allowed')), 'Protected original CPU gates/bounds')
    review = ap['root_source_admission']
    require(ap['source_sha256'] == {**prep['source_sha256'], str(CPU_PREP): sha(CPU_PREP), review['path']: review['sha256']}, 'CPU exact source closure')
    for path, digest in ap['source_sha256'].items(): require(sha(path) == digest, 'CPU bound source/actual metadata changed')
    gpu_prep, job, launch, receipt = producer(); out = JOB / 'worker'; comparison = read(out / 'comparison.json')
    require(read(out / 'plan.json') == read(GPU_AP), 'Executed GPU plan exact')
    tolerance = gpu_prep['tolerances_predeclared']; require(comparison['tolerances_predeclared'] == tolerance, 'Original strict thresholds')
    require(comparison['elapsed_seconds_diagnostic_only'] <= 280 and comparison['peak_summed_native_rss_bytes'] <= 48 * 2**30
            and all(v <= 8192 for v in comparison['peak_board_increment_mib'].values()), 'Actual original time/RSS/GPU bounds')
    old = read(HERE / 'sft31-layer-owner-checkpoint-readout-v1.json'); require(old['numerical_qualification'] is False, 'Old strict gate retained false')
    old_keys = {r['case']: set(r['metrics']) for r in old['rank_cases']}
    rows = comparison['comparisons']; require(len(rows) == 12 and {(r['rank'], r['case']) for r in rows} == {(r, c) for r in range(6) for c in range(2)}, 'All6×2 numerical rows')
    for row in rows:
        require(set(row['metrics']) == old_keys[row['case']], 'Original exact output/input/LoRA metric coverage')
        for name, m in row['metrics'].items():
            require(all(math.isfinite(m[k]) for k in ('relative_l2', 'cosine', 'max_error_over_reference_rms')), 'Finite full-array numerical metrics')
            limit = tolerance['output_relative_l2' if name == 'output' else 'gradient_relative_l2']
            valid = m['relative_l2'] <= limit and m['cosine'] >= tolerance['cosine_min'] and m['max_error_over_reference_rms'] <= tolerance['max_error_over_reference_rms_max']
            require(m['numerically_qualified'] == valid, 'Original numerical gate evaluated exactly')
        require(row['numerically_qualified'] == all(m['numerically_qualified'] for m in row['metrics'].values()), 'Per-row numerical gate')
    numeric = all(row['numerically_qualified'] for row in rows)
    require(comparison['numerically_qualified'] == numeric, 'Entire original numerical gate')
    ranks = []
    for rank in range(6):
        pair = [read(out / mode / f'rank{rank}.result.json') for mode in ('control', 'candidate')]
        for mode, record in zip(('control', 'candidate'), pair):
            config = read(out / mode / 'config.json'); boot = read(out / mode / f'rank{rank}.boot.json')
            require(config['uuids'] == launch['uuids'] and boot['token'] == config['token'] and boot['rank'] == rank, 'Source-bound native UUID/token/rank')
            envelopes = [read(out / mode / f'rank{rank}.startup-{phase}.json')
                         for phase in ('pre_framework', 'pre_cuda', 'post_cuda', 'pre_nccl', 'post_nccl')]
            require(all(e['rank'] == rank and e['pid'] == boot['pid'] and e['RLIMIT_AS_bytes'] == envelopes[0]['RLIMIT_AS_bytes']
                        for e in envelopes), 'Original inherited GPUAS unchanged across actual startup')
            require([e['monotonic_seconds'] for e in envelopes] == sorted(e['monotonic_seconds'] for e in envelopes)
                    and not (out / mode / f'rank{rank}.startup-nccl_error.json').exists(), 'Successful original CUDA/NCCL startup phase order')
            require(record['rank'] == rank and record['mode'] == mode and len(record['cases']) == 2, 'Actual rank/case coverage')
            require(record['executed_native_base_sha256'] == job['source_sha256'][str(ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py')]
                and record['executed_native_bridge_sha256'] == '5ca27f3443d2b3f1f134488c173a64d349d36b504f75c39a97427ca5a480cec3', 'Actual current native+original owner bridge')
            require(all(job['source_sha256'].get(p) == d for p, d in record['source_sha256'].items()), 'Actual executed Python source subset')
            require(record['setup_allocator_peak_bytes'] <= 5 * 2**30 and all(c['allocator_peak_bytes'] <= 5 * 2**30 for c in record['cases']), 'Original Torch5GiB cap')
        require(pair[0]['loader_proof']['projections'] == pair[1]['loader_proof']['projections'] and len(pair[0]['loader_proof']['projections']) == 13
                and pair[0]['loader_proof']['managed_frozen_projection_count'] == 13 and pair[1]['loader_proof']['managed_frozen_projection_count'] == 0, 'GPU local frozen bytes/state equality and ownership13→0')
        for case in range(2):
            a, b = [r['cases'][case] for r in pair]
            require(a['initial_adapter_sha256'] == b['initial_adapter_sha256'] and a['tokens'] == b['tokens'] == gpu_prep['cases'][case]['tokens_per_rank'][rank], 'Common represented adapter/input schedule')
            events = b['events']; order = [e['layer'] for e in events if e['event'] == 'owner_acquire']
            require(order == [5, 4] and [e['layer'] for e in events if e['event'] == 'owner_release'] == [5, 4], 'Actual bounded owner acquire/release order')
            for cursor, layer in enumerate([5, 4]):
                acquire = next(i for i, e in enumerate(events) if e == {'event': 'owner_acquire', 'layer': layer, 'cursor': cursor})
                pre = next(i for i, e in enumerate(events) if e['event'] == 'fsdp_pre_backward' and e['layer'] == layer)
                require(acquire < pre and any(e['event'] == 'decoder_forward' and e['layer'] == layer and e['phase'] == 'backward' for e in events), 'Actual owner-before-FSDP/checkpoint replay')
            metadata = b['saved_tensor_slots_by_phase_type_shape']
            require(any(':pack:DTensor:' in k for k in metadata) and any(':unpack:DTensor:' in k for k in metadata), 'Original saved-DTensor slots exercised')
        ranks.append({'rank': rank, 'GPU_local_bytes_state_equal': True, 'managed_dense_control_candidate': [13, 0], 'owner_lifetime_and_checkpoint_gates': True})
    payloads = {}
    for path, expected in prep['arrays'].items():
        require(stat(path) == expected, 'Retained actual array identity changed before hash')
        payloads[path] = sha(path); require(stat(path) == expected, 'Retained actual array identity changed after hash')
    result = {'status': 'CURRENT_TWO_LAYER_CUDA_LOADER_OWNER_SUBSET_ASSESSED', 'actual_GPU_job': str(JOB),
        'actual_exit_code': receipt['exit_code'], 'device_state_and_owner_lifetime_qualified': True,
        'original_numerical_gate': numeric, 'previous_original_numerical_gate': False,
        'tolerances_predeclared_unchanged': tolerance, 'numerical_rows': rows, 'rank_device_owner_checks': ranks,
        'raw_payload_sha256': payloads, 'fullmodel_training_quality': 'UNMEASURED', 'performance_claim': False,
        'source_bound_GPU_manifest_sha256': sha(JOB / 'job.json'), 'CPU_plan_sha256': sha(CPU_AP),
        'CPU': {'affinity': sorted(os.sched_getaffinity(0)), 'AS_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'RSS_HWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'seconds': time.monotonic() - start}}
    require(result['CPU']['RSS_HWM_bytes'] <= 256 * 2**20, 'Bounded CPU RSS')
    output.mkdir(parents=True, exist_ok=True); write(output / 'result.json', result)
    print(json.dumps({'status': result['status'], 'original_numerical_gate': numeric, 'CPU': result['CPU']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--make-proposal', action='store_true'); p.add_argument('--run', action='store_true')
    p.add_argument('--plan', type=Path); p.add_argument('--output', type=Path); a = p.parse_args()
    if a.make_proposal: make_proposal()
    elif a.run: run(a.plan, a.output)
    else: print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
