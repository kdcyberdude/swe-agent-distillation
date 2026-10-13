"""Leased operation probe for unchanged native attention and global query chunk512.

Short mode compares the same retained1924 BF16 inputs to their FP32 oracles.
Long mode times syntheticT32212 native operations; it does not establish MFU.
Only query geometry changes: dK/dV accumulation grouping and rounding can differ.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time
from types import ModuleType

import large_sft_attention_probe as numeric
import large_sft_attention_long_probe as synthetic

HERE = Path(__file__).resolve().parent
NATIVE = HERE / 'research/baseline32k-large-natural-attention-v1.py'
LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)
LIMIT = 12 * 2**30
PROVISIONAL_POLICY = dict(relative_L2_max=dict(numeric.POLICY['relative_L2_max']),
    finite_required=True, coordinate_qualification_pending=True,
    scope='Norm and finite screen for bounded performance dispatch only. Historical maxRMS/outliers remain diagnostics; no numerical or training qualification.')


def provisional_pass(metrics):
    return all(value['finite'] and value['relative_L2'] <= PROVISIONAL_POLICY['relative_L2_max'][name]
        for name, value in metrics.items())


def transform(core, pointwise, chunk, short=False):
    if chunk not in (256, 512):
        raise ValueError('Only native256 and sibling512')
    originals = core, pointwise
    seams = [[], []]
    if short:
        seams[0].append((f'q.shape[2] not in {LENGTHS!r}', f'q.shape[2] not in {(1924, *LENGTHS)!r}'))
        seams[1].append((f'total not in {LENGTHS!r}', f'total not in {(1924, *LENGTHS)!r}'))
    if chunk != 256:
        seams[0].append(('chunk = 256 if window is None else 1024', 'chunk = 512 if window is None else 1024'))
        seams[1].append(('(256 if window is None else 1024)', '(512 if window is None else 1024)'))
    rendered = []
    for index, source in enumerate(originals):
        for before, after in seams[index]:
            expected = 2 if index == 1 and before.startswith('(256') else 1
            if source.count(before) != expected or after in source:
                raise ValueError('Exact query geometry seam')
            source = source.replace(before, after)
        inverse = source
        for before, after in reversed(seams[index]):
            inverse = inverse.replace(after, before)
        if inverse != originals[index]:
            raise ValueError('Whole geometry inverse')
        ast.parse(source)
        rendered.append(source)
    return tuple(rendered)


def provider_sources():
    provider = numeric.load_module(NATIVE, 'native_chunk_source')
    core, pointwise, binding = provider.sources()
    return core, pointwise, binding


def create(torch, chunk, short):
    core, pointwise, binding = provider_sources()
    core, pointwise = transform(core, pointwise, chunk, short)
    namespace = {}
    exec(compile(pointwise, str(__file__) + ':geometry', 'exec'), namespace)
    module = ModuleType('private_native_chunk_' + str(chunk))
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, binding._bind_kernel())
    exec(compile(core, str(__file__) + ':core', 'exec'), module.__dict__)
    return binding._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


def identities():
    core, pointwise, _ = provider_sources()
    return dict(probe_sha256=numeric.sha(__file__), native_entry_sha256=numeric.sha(NATIVE),
        rendered_core_sha256=hashlib.sha256(core.encode()).hexdigest(),
        rendered_pointwise_sha256=hashlib.sha256(pointwise.encode()).hexdigest(),
        numeric_helper_sha256=numeric.sha(numeric.__file__), synthetic_helper_sha256=numeric.sha(synthetic.__file__),
        v3_metrics_sha256=numeric.sha(HERE / 'large_sft_attention_numerical_v2.py'))


def check_cpu():
    core, pointwise, _ = provider_sources()
    checks = []
    for chunk in (256, 512):
        for short in (False, True):
            changed, _ = transform(core, pointwise, chunk, short)
            namespace = {}
            # Execute only pure geometry functions, without framework/kernel binding.
            tree = ast.parse(changed)
            functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('blocks', 'allowed')]
            exec(compile(ast.Module(body=functions, type_ignores=[]), '<geometry-check>', 'exec'), namespace)
            for length in ((1924,) if short else LENGTHS):
                for window in (None, 1024):
                    blocks = namespace['blocks'](length, window)
                    assert blocks[0][0] == 0 and blocks[-1][1] == length
                    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
                    assert blocks == list(reversed(namespace['blocks'](length, window, reverse=True)))
                    for start, end, first in blocks:
                        assert 0 <= first <= start < end <= length
                        assert end - start <= (chunk if window is None else 1024)
                        for query in (start, end - 1):
                            for key in (first, max(0, query - 1024), query, min(length - 1, query + 1)):
                                expected = key <= query and (window is None or key > query - window)
                                assert namespace['allowed'](query, key, length, window) == expected
            checks.append(dict(chunk=chunk, short=short))
    return dict(geometry_checks=checks, GPU_calls=0, numerical_qualified=False, sources=identities())


def run(args, report):
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(HERE.parents[1]))
    from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(LIMIT / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.manual_seed(20261013)
    report.update(device=torch.cuda.get_device_name(), torch=torch.__version__, source_identities=identities())
    if args.mode == 'long' and 512 in args.chunks:
        if args.short_receipt is None:
            raise ValueError('Long512 requires a passed same-source short receipt')
        receipt = json.loads(args.short_receipt.read_text())
        if receipt.get('mode') != 'short' or not receipt.get('candidate_promising') or receipt.get('source_identities') != report['source_identities']:
            raise ValueError('Short screen failed or source identity changed')
        report['short_admission_sha256'] = numeric.sha(args.short_receipt)

    def measure(row, label, function, keep=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        phase = dict(label=label, allocated_before_bytes=before)
        row['phases'].append(phase)
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.monotonic()
        first.record()
        try:
            output = function()
            last.record()
            torch.cuda.synchronize()
            phase.update(host_seconds=time.monotonic() - start, cuda_seconds=first.elapsed_time(last) / 1000,
                output_bytes=synthetic.output_bytes(output))
        finally:
            phase.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if phase['peak_reserved_bytes'] > LIMIT or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
            raise MemoryError('GPU12GiB/host4GiB budget')
        phase['finite'] = synthetic.outputs_finite(torch, output)
        if not phase['finite']:
            raise FloatingPointError('Nonfinite native output')
        return output if keep else None

    kinds = ['global'] if args.mode == 'short' else (['local', 'global'] if args.kind == 'both' else [args.kind])
    for kind in kinds:
        manifest_path = synthetic.FIXTURES / (kind + '.json')
        if numeric.sha(manifest_path) != synthetic.SCALES[kind]['manifest_sha256']:
            raise ValueError('Retained metadata changed')
        manifest = json.loads(manifest_path.read_text())
        window = manifest['window']
        if args.mode == 'short':
            payload = Path(manifest['payload']['path'])
            if numeric.sha(payload) != manifest['payload']['sha256']:
                raise ValueError('Retained input bytes changed')
            cpu = load_file(str(payload))
            inputs = []
            for name in ('Q', 'K', 'V', 'gO'):
                meta = manifest['tensors'][name]
                value = torch.empty_strided(meta['shape'], meta['stride'], device='cuda', dtype=torch.bfloat16)
                value.copy_(cpu[name]); inputs.append(value)
            del cpu
            q, k, v, incoming = inputs
            reference_path = numeric.REFERENCES / (kind + '-FP32-reference.safetensors')
            if numeric.sha(reference_path) != numeric.REFERENCE_SHA[kind]:
                raise ValueError('Same-input FP32 oracle changed')
            reference = load_file(str(reference_path), device='cuda')
        else:
            shape = synthetic.geometry(kind)
            q, k, v = (synthetic.represented(torch, shape[name], synthetic.SCALES[kind][name], head_major=True) for name in ('Q', 'K', 'V'))
            incoming = torch.zeros(shape['gO'], dtype=torch.bfloat16, device='cuda')
            incoming[:, -47:].normal_(0, synthetic.SCALES[kind]['gO_nonzero'])
        if not synthetic.outputs_finite(torch, (q, k, v, incoming)) or not bool(incoming.count_nonzero()):
            raise ValueError('Finite represented inputs and nonzero incoming required')
        baseline = None
        for chunk in ([256] if kind == 'local' else args.chunks):
            row = dict(kind=kind, chunk=chunk, length=q.shape[2], phases=[], comparisons={}, manifest_sha256=numeric.sha(manifest_path),
                input_bytes=synthetic.output_bytes((q, k, v, incoming)), input_strides=[list(x.stride()) for x in (q, k, v, incoming)])
            report['cases'].append(row)
            backend = create(torch, chunk, args.mode == 'short')
            report['attention_flags'] = backend.flags()
            y = measure(row, 'forward_warmup', lambda: backend.forward(q, k, v, window), keep=args.mode == 'short')
            gradients = measure(row, 'vjp_warmup', lambda: backend.vjp(q, k, v, incoming, window), keep=args.mode == 'short')
            if args.mode == 'short':
                actual = dict(zip(('Y', 'gQ', 'gK', 'gV'), (y, *gradients)))
                row['comparisons']['to_FP32'] = {name: operation_errors(torch, value, reference[name], name) for name, value in actual.items()}
                if baseline is None:
                    baseline = actual
                else:
                    row['comparisons']['to_chunk256'] = {name: operation_errors(torch, value, baseline[name], name) for name, value in actual.items()}
                row['historical_coordinate_screen_pass'] = all(metric['original_policy_passed'] and metric['significant_outlier_count'] == 0 for metric in row['comparisons']['to_FP32'].values())
                row['v3_operation_bound_pass'] = all(metric['passed'] for metric in row['comparisons']['to_FP32'].values())
                row['structural_zero_diagnostics'] = dict(single_legal_key_query0_dQ_max_absolute=float(actual['gQ'][:, :, 0].abs().max()),
                    exact_zero_reference_row_leakage={name: metric['exact_zero_row_leakage_count'] for name, metric in row['comparisons']['to_FP32'].items()},
                    interpretation='Query0 has one causal key; shared key0 gradients include all other queries and are not structurally zero. Diagnostic only; singleton nonzero-incoming and independent zero-VJP qualification remain separate.')
                row['screen_pass'] = provisional_pass(row['comparisons']['to_FP32'])
                row['coordinate_qualification_pending'] = True
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
                    raise MemoryError('4GiB host RSS during numerical diagnostics')
                del actual, y, gradients
            for repeat in range(2):
                measure(row, 'forward_timed', lambda: backend.forward(q, k, v, window))
                measure(row, 'vjp_timed', lambda: backend.vjp(q, k, v, incoming, window))
            row['medians'] = {phase: {clock: statistics.median(p[clock] for p in row['phases'] if p['label'] == phase + '_timed') for clock in ('host_seconds', 'cuda_seconds')} for phase in ('forward', 'vjp')}
            row['attention_including_replay_seconds'] = 2 * row['medians']['forward']['cuda_seconds'] + row['medians']['vjp']['cuda_seconds']
            row['peak_reserved_bytes'] = max(p['peak_reserved_bytes'] for p in row['phases'])
            row['peak_allocated_bytes'] = max(p['peak_allocated_bytes'] for p in row['phases'])
            print(json.dumps(dict(kind=kind, chunk=chunk, medians=row['medians'], screen_pass=row.get('screen_pass'))), flush=True)
            del backend
        if args.mode == 'short':
            report['short_screen_pass'] = args.chunks == [256, 512] and all(row['screen_pass'] for row in report['cases'])
            base, candidate = report['cases']
            report['short_speedup_including_replay'] = base['attention_including_replay_seconds'] / candidate['attention_including_replay_seconds']
            report['candidate_promising'] = report['short_screen_pass'] and report['short_speedup_including_replay'] > 1.02
            del baseline, reference, inputs
        del q, k, v, incoming
        torch.cuda.synchronize(); torch.cuda.empty_cache()
    if args.mode == 'long' and args.kind == 'both':
        local = next(row for row in report['cases'] if row['kind'] == 'local')
        report['synthetic_attention_seconds_per_update'] = {str(row['chunk']): 50 * local['attention_including_replay_seconds'] + 10 * row['attention_including_replay_seconds'] for row in report['cases'] if row['kind'] == 'global'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-cpu', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--mode', choices=('short', 'long'), default='short')
    parser.add_argument('--kind', choices=('local', 'global', 'both'), default='both')
    parser.add_argument('--chunks', type=int, nargs='+', default=[256, 512])
    parser.add_argument('--short-receipt', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.check_cpu:
        print(json.dumps(check_cpu())); return
    if args.chunks not in ([256], [256, 512]):
        parser.error('--chunks must be256 or256512')
    if args.mode == 'short' and args.chunks != [256, 512]:
        parser.error('Short mode requires matched256512')
    if not args.run or os.environ.get('CUDA_VISIBLE_DEVICES') not in synthetic.GPU_UUIDS or args.output is None:
        parser.error('--run, output and one parent-leased physicalGPU0–5 UUID required')
    if args.output.exists():
        parser.error('Retain previous output; choose a new path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '2'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    report = dict(schema='large_sft_native_chunk_operation_v1', mode=args.mode, cases=[], GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],
        numerical_qualified=False, training_quality_qualified=False, sustained_MFU=None,
        historical_diagnostic_policy=numeric.POLICY, provisional_performance_dispatch_policy=PROVISIONAL_POLICY,
        coordinate_qualification_pending=True,
        budget=dict(seconds=180, CPU_threads=2, host_RSS_bytes=4 * 2**30, GPU_reserved_bytes=LIMIT),
        scope='Short same-input FP32 oracle screen or syntheticT32212 operation timings. Two warmed samples plus warmup. VJP recomputesP. Update estimate includes one checkpoint replay; no full-model timing or MFU claim.',
        changed_arithmetic='Global query geometry only; contraction grouping and ordered dK/dV accumulation rounding may differ; originalBF16 dual-product/masks/GQA/strict flags retained.')
    def timeout(_signal, _frame):
        raise TimeoutError('180-second worker budget')
    start = time.monotonic(); signal.signal(signal.SIGALRM, timeout); signal.alarm(180)
    try:
        run(args, report)
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        signal.alarm(0)
        report['wall_seconds'] = time.monotonic() - start
        report['peak_host_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
