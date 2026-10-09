"""One fixed-reset host-layout update versus historical gpu_only: screening only."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

STARTED = time.monotonic()
os.sched_setaffinity(0, {24, 25})
import torch
from safetensors import safe_open

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[3]
RESEARCH = Path(__file__).parent
MANIFEST = RESEARCH / 'sft31-host-input-cache-v1-candidate-manifest.json'
HISTORICAL = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_gpu_only_prepared_candidate_v1_r1/worker'
LIMIT = 306561024
TOLERANCE = {'absolute_loss': .002, 'gradient_relative_l2': .02}
RSS_LIMIT = 1024**3
STOP = threading.Event()
spec = importlib.util.spec_from_file_location('host_cache_source_proof', RESEARCH / 'sft31_host_input_cache_static_v1.py')
static = importlib.util.module_from_spec(spec)
spec.loader.exec_module(static)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def evidence(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'sha256': sha(path), 'bytes': path.stat().st_size}


def update_tensor_hash(digest, tensor):
    view = memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()).cast('B')
    for start in range(0, len(view), 1024**2):
        digest.update(view[start:start + 1024**2])


def guardian():
    while not STOP.wait(.02):
        current_rss = next(int(line.split()[1]) * 1024 for line in Path('/proc/self/status').read_text().splitlines()
                           if line.startswith('VmRSS:'))
        if current_rss > RSS_LIMIT or time.monotonic() - STARTED >= 110:
            os._exit(86)


def completed(worker):
    result = json.loads((worker / 'result.json').read_text())
    receipt = json.loads((worker.parent / 'receipt.json').read_text())
    job = json.loads((worker.parent / 'job.json').read_text())
    require(receipt.get('exit_code') == 0 and not receipt.get('timed_out'), 'Job must finish successfully')
    require(result['model'] == '31b' and result['world_size'] == 6 and not result['trajectory']
            and len(result['aggregate']) == 1 and len(result['per_rank']) == 6, 'Require one six-GPU fixed reset update')
    require(not result['diagnostic_timing'] and not result.get('full_adapter_export')
            and not result.get('heldout_quality') and result['profiled_repetition'] is None,
            'This screen must have no profile, trajectory, quality or adapter export')
    require(all(item['rank'] == i and len(item['rows']) == 2 for i, item in enumerate(result['per_rank'])), 'Rank/update coverage')
    require(job['source_sha256'][str(static.WORKER)] == result['source_sha256'], 'Admitted/result worker source differs')
    for digest in set(job['source_sha256'].values()):
        require(sha(worker.parent / 'sources' / digest) == digest, 'Archived source hash differs')
    return result, job


def validate_rows(result, host):
    for rank, item in enumerate(result['per_rank']):
        for repetition, row in enumerate(item['rows']):
            require(row['repetition'] == repetition and row['warmup'] == (repetition == 0)
                    and not row['profiled'] and row['optimizer_step'] == 1, 'Reset/update protocol differs')
            require(math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm'])
                    and row['adapter_grad_norm'] > 0, 'Nonfinite loss or gradient norm')
            phase_names = ['forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds',
                           'optimizer_seconds', 'final_sync_wait_seconds']
            require(all(math.isfinite(row[name]) and row[name] >= 0 for name in phase_names), 'Invalid phase timing')
            require(math.isclose(sum(row[name] for name in phase_names), row['step_seconds'], rel_tol=1e-12), 'Phase sum differs')
            cache = row['native_prepared_cache_observation']
            require(not cache['CPU_prepared_mirror_enabled'] and cache['no_CPU_mirror_device_index'] == rank,
                    'gpu_only mirror/device guard differs')
            require(all(cache[key] == 0 for key in ['CPU_prepared_bytes', 'CPU_peak_prepared_bytes', 'CPU_projection_entries']),
                    'Prepared GPU output CPU mirrors must remain zero')
            require(cache['CPU_limit_bytes'] == cache['GPU_layer_limit_bytes'] == LIMIT
                    and 0 <= cache['GPU_peak_layer_bytes'] <= LIMIT, 'Native cache bound differs')
            require(all(key == str(rank) for key in cache['GPU_active_layers']), 'Mixed-device GPU cache')
            if host:
                require(cache['CPU_input_layout_cache_enabled'] and cache['CPU_input_layout_scope'] == 'one_current_layer', 'Host cache mode differs')
                require(0 < cache['CPU_input_layout_bytes'] <= cache['CPU_input_peak_layout_bytes'] <= LIMIT
                        and 1 <= cache['CPU_input_layout_entries'] <= 4 and 0 <= cache['CPU_input_layout_layer'] < 60,
                        'Host input layout bound or layer coverage differs')
                require(cache['CPU_input_layout_hits'] > 0 and cache['CPU_input_layout_misses'] > 0
                        and cache['CPU_input_layer_evictions'] > 0, 'No real host reuse/eviction observed')
                require(cache['CPU_input_layout_hits'] + cache['CPU_input_layout_misses'] == cache['native_repack_calls'],
                        'Host hit/miss and preparation counts differ')
        if host:
            before, after = [row['native_prepared_cache_observation'] for row in item['rows']]
            require(all(after[key] >= before[key] for key in ['CPU_input_layout_hits', 'CPU_input_layout_misses',
                        'CPU_input_layer_evictions', 'native_repack_calls', 'native_forward_calls']), 'Cumulative counts went backwards')
            require(after['CPU_input_layout_hits'] > before['CPU_input_layout_hits'], 'Measured update has no host-cache reuse')
    rows = [item['rows'][1] for item in result['per_rank']]
    aggregate = result['aggregate'][0]
    seconds = max(row['step_seconds'] for row in rows)
    require(math.isclose(aggregate['step_seconds'], seconds, rel_tol=1e-12), 'Aggregate step differs')
    require(math.isclose(aggregate['loss'], sum(row['global_loss_contribution'] for row in rows), rel_tol=1e-12), 'Global masked loss differs')
    require(math.isclose(aggregate['input_tokens_per_second'], sum(row['input_tokens'] for row in rows) / seconds, rel_tol=1e-12), 'Global input rate differs')
    joules = [row['energy']['joules'] for row in rows]
    if all(value is not None for value in joules):
        require(all(math.isfinite(value) and value >= 0 for value in joules), 'Invalid board energy')
        require(math.isclose(aggregate['joules'], sum(joules), rel_tol=1e-12), 'Aggregate board energy differs')
    else:
        require(aggregate['joules'] is None, 'Missing energy must remain null')


def gradients(reference, candidate, names):
    digests, rows = [hashlib.sha256(), hashlib.sha256()], []
    zero_a, nonzero_b = [0, 0], [0, 0]
    with safe_open(str(reference), framework='pt', device='cpu') as a, safe_open(str(candidate), framework='pt', device='cpu') as b:
        require(set(a.keys()) == set(b.keys()) == {f'parameter_{i}' for i in range(len(names))}, 'Gradient keys/parameter count differ')
        for key in sorted(a.keys(), key=lambda k: int(k.removeprefix('parameter_'))):
            index = int(key.removeprefix('parameter_'))
            ta, tb = a.get_tensor(key), b.get_tensor(key)
            require(ta.dtype == tb.dtype and ta.shape == tb.shape, 'Gradient representation differs')
            require(bool(torch.isfinite(ta).all()) and bool(torch.isfinite(tb).all()), 'Nonfinite raw adapter gradient')
            nonzero = [bool(value.ne(0).any()) for value in (ta, tb)]
            for i, value in enumerate((ta, tb)):
                update_tensor_hash(digests[i], value)
                if 'lora_A' in names[index]:
                    require(not nonzero[i], 'Reset B=0 update must have zero raw LoRA A gradients')
                    zero_a[i] += 1
                elif 'lora_B' in names[index]:
                    nonzero_b[i] += int(nonzero[i])
                else:
                    raise ValueError('Non-LoRA trainable parameter')
            aa, bb = ta.double(), tb.double()
            difference = aa - bb
            norm, error = float(aa.square().sum()), float(difference.square().sum())
            exact = torch.equal(ta.contiguous().reshape(-1).view(torch.uint8), tb.contiguous().reshape(-1).view(torch.uint8))
            rows.append({'parameter': key, 'name': names[index], 'shape': list(ta.shape), 'dtype': str(ta.dtype),
                         'elements': ta.numel(), 'baseline_square_sum': norm, 'difference_square_sum': error,
                         'relative_l2_error': math.sqrt(error / norm) if norm else None,
                         'max_abs_error': float(difference.abs().max()), 'error_RMS': math.sqrt(error / ta.numel()),
                         'exact_gradient_bytes': exact, 'nonzero': nonzero})
    require(all(value > 0 for value in zero_a + nonzero_b), 'Reset update must exercise A/B adapter contract')
    norm, error = sum(row['baseline_square_sum'] for row in rows), sum(row['difference_square_sum'] for row in rows)
    return {'raw_gradient_sha256': [value.hexdigest() for value in digests],
            'zero_lora_A_parameter_count': zero_a, 'nonzero_lora_B_parameter_count': nonzero_b,
            'relative_l2_error': math.sqrt(error / norm) if norm else None,
            'exact_gradient_bytes': all(row['exact_gradient_bytes'] for row in rows), 'parameters': rows}


def analyze(candidate):
    manifest = json.loads(MANIFEST.read_text())
    a, aj = completed(HISTORICAL)
    b, bj = completed(candidate)
    require(bj['command'] == manifest['command'], 'Candidate command differs from pinned screen')
    require(all(bj['source_sha256'].get(path) == digest for path, digest in manifest['source_sha256'].items()), 'Candidate admission source pins differ')
    require(a['native_prepared_cache'] == b['native_prepared_cache'] == 'gpu_only'
            and a.get('native_host_input_cache', 'none') == 'none' and b['native_host_input_cache'] == 'layer', 'Cache modes differ')
    unchanged = ['workload', 'precision', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
                 'inputs_sha256', 'uuids', 'lora_rank', 'lora_alpha', 'measurement_scope', 'attention',
                 'activation_storage', 'checkpoint_cache', 'softmax', 'assignment', 'example_order', 'torch', 'transformers']
    require(all(a[key] == b[key] for key in unchanged), 'Historical screen workload/library contract differs')
    runtime_diffs = {}
    for path, digest in aj['source_sha256'].items():
        if Path(path).suffix == '.py' and bj['source_sha256'].get(path) != digest:
            runtime_diffs[path] = [digest, bj['source_sha256'].get(path)]
    require(set(runtime_diffs) == {str(static.WORKER), str(static.ADAPTER)}, 'Unclassified active runtime Python source change')
    proof = static.source_proof((candidate.parent / 'sources' / bj['source_sha256'][str(static.WORKER)]).read_bytes(),
                                (candidate.parent / 'sources' / bj['source_sha256'][str(static.ADAPTER)]).read_bytes())
    validate_rows(a, False)
    validate_rows(b, True)
    for pattern in ('quality.json', 'adapters.full.safetensors', 'rank*.training-state.*'):
        require(not list(candidate.glob(pattern)), 'Inactive export/evaluation branch produced files')
    per_gpu, retained = [], []
    for rank, (ra, rb) in enumerate(zip(a['per_rank'], b['per_rank'])):
        require(ra['initial_adapter_sha256'] == rb['initial_adapter_sha256'] and ra['parameter_names'] == rb['parameter_names'], 'Initial adapters/parameter order differ')
        ar, br = ra['rows'][1], rb['rows'][1]
        require(ar['input_tokens'] == br['input_tokens'] and ar['target_tokens'] == br['target_tokens'], 'Per-rank token contract differs')
        paths = [worker / f'rank{rank}.gradients.safetensors' for worker in (HISTORICAL, candidate)]
        paired = gradients(*paths, ra['parameter_names'])
        require(paired['raw_gradient_sha256'] == [ar['gradient_sha256'], br['gradient_sha256']], 'Raw preclip gradients do not match row digests')
        before, after = [row['native_prepared_cache_observation'] for row in rb['rows']]
        deltas = {key: after[key] - before[key] for key in ['CPU_input_layout_hits', 'CPU_input_layout_misses',
                        'CPU_input_layer_evictions', 'native_repack_calls', 'native_forward_calls']}
        per_gpu.append({'physical_gpu': rank, 'uuid': b['uuids'][rank], 'initial_adapters_exact': True,
            'loss_absolute_error': abs(ar['global_loss_contribution'] - br['global_loss_contribution']),
            'gradients': paired, 'historical_row': ar, 'candidate_row': br,
            'candidate_warmup_cache': before, 'measured_update_cache_count_delta': deltas,
            'step_seconds_change_pct': 100 * (br['step_seconds'] / ar['step_seconds'] - 1),
            'board_energy_change_pct': 100 * (br['energy']['joules'] / ar['energy']['joules'] - 1)
                if br['energy']['joules'] is not None and ar['energy']['joules'] else None})
        retained.extend(evidence(path) for path in paths)
    aa, bb = a['aggregate'][0], b['aggregate'][0]
    loss_error = abs(aa['loss'] - bb['loss'])
    return {'schema': 'sft31_host_input_cache_readout_v1', 'candidate': str(candidate.resolve()),
        'historical_gpu_only_reference': str(HISTORICAL), 'screening_only_not_current_matched_pair': True,
        'source_proof': proof, 'runtime_source_differences': runtime_diffs,
        'qualification': {'repeatability': 'one fixed reset update versus earlier single run',
                          'numerical_accuracy': 'finite named-gradient diagnostics; hashes are diagnostic only',
                          'higher_precision_accuracy': 'unmeasured', 'training_quality': 'unmeasured'},
        'loss_absolute_error': loss_error, 'existing_BF16_diagnostic_budget': TOLERANCE,
        'existing_BF16_diagnostic_budget_pass': loss_error <= TOLERANCE['absolute_loss'] and all(
            row['gradients']['relative_l2_error'] is not None and row['gradients']['relative_l2_error'] <= TOLERANCE['gradient_relative_l2']
            for row in per_gpu),
        'historical_screening': {'input_tokens_per_second': [aa['input_tokens_per_second'], bb['input_tokens_per_second']],
            'step_seconds': [aa['step_seconds'], bb['step_seconds']], 'GPU_board_joules': [aa['joules'], bb['joules']],
            'throughput_change_pct': 100 * (bb['input_tokens_per_second'] / aa['input_tokens_per_second'] - 1),
            'energy_change_pct': 100 * (bb['joules'] / aa['joules'] - 1) if aa['joules'] and bb['joules'] is not None else None,
            'measured_loops': [a['measured_loop'], b['measured_loop']]},
        'per_gpu': per_gpu, 'actual_training_DRAM_GB_s': None,
        'evidence': retained + [evidence(worker / 'result.json') for worker in (HISTORICAL, candidate)] +
                    [evidence(worker.parent / name) for worker in (HISTORICAL, candidate) for name in ('job.json', 'receipt.json', 'launch.json')] +
                    [evidence(MANIFEST), evidence(Path(__file__)), evidence(Path(static.__file__))],
        'limitations': ['Historical gpu_only comparison is a screening result, not a freshly matched control, repeatability or quality qualification.',
            'Exact pre-HtoD bytes and inactive-branch AST proof do not guarantee identical runtime numerical reductions or board/scheduling conditions.',
            'One B=0 reset update proves the zero-A first-update contract only; no later-update/Adam-state/quality claim.',
            'Optimizer step1 is source-pinned worker observation; raw Adam state is not exported in this protocol.',
            'Cache observations are cumulative source-level counts, not measured PCIe/DRAM traffic or process-memory bounds.',
            'PreparedCPUmirrors stay zero; hostlayout cache retains≤306561024B/rank. HtoD/repack remain; no raw bandwidth claim.',
            'Header/size/stat and model config pinned; full historical23GB checkpoint checksum unavailable.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not torch.cuda.is_initialized(), 'CPU-only reader')
    thread = threading.Thread(target=guardian, daemon=True)
    thread.start()
    report = analyze(args.candidate)
    require(not torch.cuda.is_initialized(), 'Reader created CUDA context')
    STOP.set()
    thread.join(timeout=1)
    report['CPU_readout_resources'] = {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 2,
        'wall_seconds': time.monotonic() - STARTED, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RSS_limit_bytes': RSS_LIMIT, 'CUDA_initialized': False}
    require(report['CPU_readout_resources']['peak_RSS_bytes'] <= RSS_LIMIT, 'Readout RSS bound exceeded')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
