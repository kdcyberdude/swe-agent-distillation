"""Offline validation and SDPA-versus-RoPE verdict for the actual capture."""
import argparse
from collections import Counter
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
HELPER = HERE / 'sft31_layer_owner_backward_readout_v1.py'
spec = importlib.util.spec_from_file_location('offline_backward_metrics', HELPER)
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
read, sha, require, tensor, keys, metrics = [getattr(helper, name) for name in ('read', 'sha', 'require', 'tensor', 'keys', 'metrics')]


def guard(start):
    require(time.monotonic() - start < 110, '110s CPU readout deadline')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 4 * 1024**3, '4GiB CPU cap')


def same(a, b):
    import torch
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def old_process_alive(boot):
    path = Path(f'/proc/{boot["pid"]}/stat')
    try:
        fields = path.read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return int(fields[19]) == boot['proc_start_ticks'] and fields[0] != 'Z'


def run(job):
    start = time.monotonic(); evidence = {}
    receipt, manifest, launch = [read(job / name) for name in ('receipt.json', 'job.json', 'launch.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation'), 'Failed actual capture cannot qualify boundaries')
    require(launch['gpus'] == list(range(6)) and len(launch['cores']) <= 18, 'Allocation changed')
    require(sha(job / 'job.json') == launch['job_sha256'], 'Launch manifest changed')
    for original, digest in manifest['source_sha256'].items():
        path = job / 'sources' / digest; require(sha(path) == digest, 'Archived source changed: ' + original)
        evidence[str(path)] = digest
    worker = job / 'worker'; plan, completion = [read(worker / name) for name in ('plan.json', 'trace-completion.json')]
    require(completion['peak_summed_native_rss_bytes'] <= 48 * 1024**3 and
        all(v <= 8192 for v in completion['peak_board_increment_mib'].values()), 'Observed resource cap exceeded')
    for mode in ('control', 'candidate'):
        directory = worker / mode; config = read(directory / 'config.json')
        require(config['uuids'] == launch['uuids'], 'Actual UUID order changed')
        for rank in range(6):
            guard(start)
            boot, result = [read(directory / f'rank{rank}.{name}.json') for name in ('boot', 'result')]
            require(boot['token'] == config['token'] and boot['rank'] == rank and not old_process_alive(boot), 'Rank identity/cleanup failed')
            require(result['case'] == 1 and result['tokens'] == plan['case']['tokens_per_rank'][rank]
                and result['rank'] == rank and result['mode'] == mode, 'Fixture changed')
            require(result['case_allocator_peak_bytes'] <= 5 * 1024**3, 'Torch allocator cap exceeded')
            if mode == 'candidate':
                require([e['layer'] for e in result['events'] if e['event'] == 'owner_acquire'] == [5, 4]
                    and [e['layer'] for e in result['events'] if e['event'] == 'owner_release'] == [5, 4], 'Owner lifecycle changed')
            path = directory / f'rank{rank}.trace.safetensors'
            require(sha(path) == result['array_sha256'], 'Original actual arrays changed')
            evidence[str(path)] = result['array_sha256']
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(not torch.cuda.is_initialized(), 'Offline reader initialized CUDA')
    rows = []
    for rank in (2, 3):
        guard(start); directories = [worker / mode for mode in ('control', 'candidate')]
        records = [read(directory / f'rank{rank}.attention.json') for directory in directories]
        results = [read(directory / f'rank{rank}.result.json') for directory in directories]
        require(results[0]['initial_adapter_sha256'] == results[1]['initial_adapter_sha256'], 'Common state differs')
        paths = [directory / f'rank{rank}.attention.safetensors' for directory in directories]
        for path, record in zip(paths, records):
            require(sha(path) == record['array_sha256'], 'Actual attention array changed')
            evidence[str(path)] = record['array_sha256']
        require(records[0]['configuration'] == records[1]['configuration'], 'Original attention configuration differs')
        config = records[0]['configuration']
        require(config['actual_backend'] == 'gemma_tiled_efficient_training_v8' and config['query_chunk'] == 1024
            and config['backward_query_head_chunk'] == 4 and config['groups'] == 8 and config['window'] is None
            and config['allow_bf16_reduced_precision_reduction'] is False and config['allow_tf32'] is False, 'Original arithmetic controls changed')
        values = {}
        for key in sorted(keys(paths[0])):
            guard(start); a, b = [tensor(path, key) for path in paths]
            values[key] = metrics(b, a); del a, b
        require(all(values[name]['raw_bytes_exact'] for name in ('attention.Q', 'attention.K', 'attention.V',
            'attention.Y', 'attention.gO', 'query_norm.X', 'query_norm.Y', 'query_norm.W')), 'Common actual forward/upstream differs')
        count = math.ceil(results[0]['tokens'] / 1024); route, kernel_names, chrome = {}, {}, {}
        for mode, directory, path, record in zip(('control', 'candidate'), directories, paths, records):
            require(len([r for r in record['records'] if r['kind'] == 'original_attention_backward_once']) == 1, 'Original attention backward count changed')
            for name in ('Q', 'K'):
                pieces = [tensor(path, f'rope.{name}.piece{i}.Y') for i in range(count)]
                actual = tensor(path, 'attention.' + name)
                require(same(torch.cat(pieces, dim=1).transpose(1, 2), actual), 'Actual postRoPE attention route differs')
                del pieces, actual
            pieces = [tensor(path, f'rope.Q.piece{i}.X') for i in range(count)]
            actual = tensor(path, 'query_norm.Y'); require(same(torch.cat(pieces, dim=1), actual), 'Qnorm toRoPE route differs')
            del pieces, actual
            actual = tensor(path, 'attention.gQ')
            for index in range(count):
                piece = tensor(path, f'rope.Q.piece{index}.gO'); start_t = index * 1024
                require(same(actual[:, :, start_t:start_t + piece.shape[1]].transpose(1, 2), piece), 'Actual attentiongQ toRoPE route differs')
                del piece
            del actual
            pieces = [tensor(path, f'rope.Q.piece{i}.gI') for i in range(count)]
            actual = tensor(path, 'query_norm.gY'); require(same(torch.cat(pieces, dim=1), actual), 'Actual RoPE toQnorm route differs')
            del pieces, actual
            profile_path = directory / f'rank{rank}.attention-chrome.json'; profile_sha = sha(profile_path)
            require(profile_sha == next(r['profile_sha256'] for r in record['records'] if r['kind'] == 'original_attention_backward_once'), 'Kernel trace changed')
            evidence[str(profile_path)] = profile_sha
            trace = read(profile_path); events = [e for e in trace['traceEvents'] if e.get('cat') == 'kernel']
            attention_kernels = [e for e in events if 'fmha' in e.get('name', '').lower() or 'attention' in e.get('name', '').lower()]
            require(attention_kernels, 'No actual SDPA CUDA kernel evidence')
            kernel_names[mode] = dict(Counter(e['name'] for e in attention_kernels))
            chrome[mode] = [{'name': e['name'], 'grid': e.get('args', {}).get('grid'), 'block': e.get('args', {}).get('block'),
                'device': e.get('args', {}).get('device')} for e in attention_kernels]
            route[mode] = 'Qnorm→originalRoPE→actualattentionQ and actualgQ→originalRoPE→QnormgY rawbytes verified'
            gc.collect()
        first = 'ATTENTION_RETURNED_QUERY_GRADIENT' if not values['attention.gQ']['raw_bytes_exact'] else \
            'ROPE_QUERY_INPUT_GRADIENT' if not values['query_norm.gY']['raw_bytes_exact'] else 'NO_QUERY_BOUNDARY_DIFFERENCE_OBSERVED'
        rows.append({'rank': rank, 'tokens': results[0]['tokens'], 'first_retained_query_difference': first,
            'control_candidate': values, 'routes_verified': route, 'original_configuration': config,
            'actual_attention_kernel_names': kernel_names, 'actual_kernel_grid_block': chrome,
            'live_layouts': {mode: record['layouts'] for mode, record in zip(('control', 'candidate'), records)}})
    for path in worker.rglob('*.json'):
        evidence[str(path)] = sha(path)
    for name in ('receipt.json', 'launch.json', 'job.json'):
        evidence[str(job / name)] = sha(job / name)
    guard(start); require(not torch.cuda.is_initialized(), 'Offline reader initialized CUDA')
    return {'schema': 'sft31_actual_attention_rope_boundary_readout_v1', 'job': str(job),
        'status': 'ACTUAL_OPERANDS_KERNELS_LIFECYCLE_VERIFIED_DIAGNOSTIC_ONLY', 'rank_results': rows,
        'trace_resources': completion, 'original_numerical_gate': False, 'tolerance_relaxation': False,
        'training_quality': 'UNMEASURED', 'whole_training_dram_gb_s': None, 'diagnostic_timing': True,
        'evidence_sha256': evidence, 'reader_source_sha256': {str(Path(__file__).resolve()): sha(Path(__file__)), str(HELPER): sha(HELPER)},
        'reader_resources': {'cpu_cores': sorted(os.sched_getaffinity(0)), 'math_threads': 4,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'elapsed_seconds': time.monotonic() - start, 'cuda_initialized': False},
        'limits': ['One instrumented control/candidate pair does not prove same-implementation repeatability or training quality.',
            'Attention8 returned query gradient is BF16 after its actual FP32SDPA/cast path; internal pre-cast FP32querygradient is not retained.',
            'Actual kernel names/grids are retained; internalnum_splitskey staysNULL unless independently derived from verified actual kernel/source geometry.',
            'Original90tensorpair gatefalse remainsunchanged. Numerical accuracy is a separate represented-operand reference task.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    report = run(args.job.resolve())
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sha256': sha(args.output), 'resources': report['reader_resources'],
        'verdicts': [{'rank': r['rank'], 'first': r['first_retained_query_difference']} for r in report['rank_results']]}))
