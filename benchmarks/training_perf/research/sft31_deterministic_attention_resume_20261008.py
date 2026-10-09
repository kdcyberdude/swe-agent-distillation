"""Default-off two-repeat strict EFFICIENT diagnostic; root allocation only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UUID = 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7'
PREPARATION = HERE / 'sft31-deterministic-attention-resume-20261008-preparation-v1.json'
PREPARATION_SHA256 = '84569785a991ee47fba3f0057c31c92164aed96c8a16e02cc9519c779d848800'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def admitted(path):
    plan = json.loads(path.read_text())
    assert plan['schema'] == 'sft31_deterministic_attention_operation_resume_20261008_v1'
    assert plan['dispatch_allowed'] is True, 'Root admission is required before --run'
    assert sha(PREPARATION) == PREPARATION_SHA256 == plan['preparation_sha256']
    original = json.loads(PREPARATION.read_text())
    assert plan['cases'] == original['cases']
    assert plan['sequence'] == ['deterministic', 'deterministic']
    assert plan['policy'] == original['numerical_policy']['unchanged_policy']
    assert plan['budget'] == original['future_root_job_budget']
    assert plan['fixture_sha256'] == original['inherited_fixture_sha256']
    assert plan['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    for source, digest in original['source_sha256'].items():
        assert plan['source_sha256'][source] == digest
    retained = json.loads((HERE / 'sft31-sdpa-replay-plan-v1.json').read_text())
    for case in plan['cases']:
        assert plan['source_sha256'][case['metadata']] == retained['source_sha256'][case['metadata']]
    return plan


def restore_layout(torch, value, layout, device):
    shape, stride, offset = layout['shape'], layout['stride'], layout['storage_offset']
    size = offset + 1 + sum((d - 1) * s for d, s in zip(shape, stride))
    storage = torch.empty(size, dtype=value.dtype, device=device)
    result = storage.as_strided(shape, stride, offset)
    result.copy_(value)
    assert list(result.stride()) == stride and result.storage_offset() == offset
    if device != 'cpu': assert result.data_ptr() % 256 == layout['data_pointer_mod256']
    return result


def difference(torch, value, reference):
    x, y = value.float(), reference.float()
    delta = x - y
    norm = float(y.square().sum(dtype=torch.float64))
    return {'raw_unequal_elements': int((value.view(torch.int16) != reference.view(torch.int16)).sum()),
        'relative_l2': (float(delta.square().sum(dtype=torch.float64)) / norm) ** .5 if norm else None,
        'max_abs': float(delta.abs().max()), 'accuracy_or_quality_gate': False}


def kernel_provenance(path, tokens):
    assert path.stat().st_size <= 8 * 1024 ** 2, 'Retain trace; defer oversized decoding to CPU reader'
    events = json.loads(path.read_text())['traceEvents']
    backward = [e for e in events if e.get('cat') == 'kernel' and 'fmha_cutlassB_f32_' in e.get('name', '')]
    grids = sorted({tuple(e['args']['grid']) for e in backward})
    assert grids == [(1, 4, 1)], 'Actual backward grid must prove one key split'
    assert len(backward) == 8 * ((tokens + 1023) // 1024)
    return {'actual_backward_kernel_names': sorted({e['name'] for e in backward}),
        'actual_backward_grids': [list(g) for g in grids], 'backward_kernel_count': len(backward),
        'num_splits_key_from_actual_grid_and_pinned_source': 1,
        'source': 'Pinned kernel_backward.h getBlocksGrid=(num_splits_key,num_heads,num_batches)',
        'FunctionEvent_decoding': False}


def disagreement_rows(torch, actual, reference, time_major=False):
    x, y = actual[0], reference[0]
    if time_major:
        x, y = x.transpose(0, 1), y.transpose(0, 1)
    rows = []
    for head in range(x.shape[0]):
        delta = x[head].float() - y[head].float()
        error = delta.square().mean(dim=-1).sqrt()
        maxima = delta.abs().max(dim=-1).values
        unequal = (x[head].view(torch.int16) != y[head].view(torch.int16)).sum(dim=-1)
        for token in torch.topk(error, min(32, error.numel())).indices.tolist():
            rows.append({'head': head, 'token': token, 'row_RMSE': float(error[token]),
                'max_abs': float(maxima[token]), 'unequal_elements': int(unequal[token])})
    return sorted(rows, key=lambda r: (-r['row_RMSE'], r['head'], r['token']))[:32]


def sampled_fp64(torch, actual, case, policy):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import metrics
    assert sha(case['FP64_proof']) == case['FP64_proof_sha256']
    with np.load(case['FP64_proof']) as proof:
        reference = proof['reference64']
        rows, heads = proof['rows'].tolist(), proof['heads'].tolist()
    assert rows == case['fixed_reference_rows'] and heads == case['reference_heads']
    selected = actual['gQ'][0][:, rows][heads].float().numpy().astype(np.float64)
    result, failures, row_failures = metrics(reference, selected, rows, heads, policy)
    result.update({'sampled_zero_reference_row_failures': int(np.sum(row_failures & (np.linalg.norm(reference, axis=-1) == 0))),
        'strict_failure_preserved': bool(failures.any() or row_failures.any()),
        'policy_changed': False, 'full_gK_gV_accuracy_assessed': False})
    return result


def run(args, plan):
    start = time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID
    assert len(os.sched_getaffinity(0)) == plan['budget']['CPU_threads'] == 2
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest
    for path, digest in plan['fixture_sha256'].items():
        assert sha(path) == digest
    from e2b_actor_density_v1 import inherited_leases
    inherited_leases((3,))
    assert not args.output.exists(), 'Output must be fresh'
    args.output.mkdir(parents=True)
    snapshots = args.output / 'source_snapshots'
    snapshots.mkdir()
    snapshot_map = {}
    for index, (path, digest) in enumerate(plan['source_sha256'].items()):
        target = snapshots / f'{index:03d}-{Path(path).name}'
        shutil.copyfile(path, target)
        assert sha(target) == digest
        snapshot_map[path] = {'snapshot': str(target), 'sha256': digest}
    shutil.copyfile(args.plan, args.output / 'executed-plan.json')
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('110-second component deadline')))
    signal.setitimer(signal.ITIMER_REAL, plan['budget']['worker_deadline_seconds'])
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(2)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0) == (8, 9)
    torch.cuda.set_per_process_memory_fraction(plan['budget']['GPU_allocator_limit_GiB'] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    original_flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as attention
    assert attention.QUERY_CHUNK == 1024 and attention.BACKWARD_QUERY_HEAD_CHUNK == 4
    result = {'schema': 'sft31_deterministic_attention_operation_result_resume_20261008_v1',
        'status': 'running', 'plan_sha256': sha(args.plan), 'preparation_sha256': PREPARATION_SHA256,
        'source_snapshots': snapshot_map, 'cases': [], 'physical_GPU': 3, 'CUDA_visible_UUID': UUID,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'training_quality': 'UNMEASURED',
        'original_full_gradient_gate_changed': False, 'numerical_promotion': False,
        'scope': 'Standalone original attention8 global operation, source imports unchanged. Only strict deterministic selection differs. No full-model causality, training-fit or speed claim.'}
    try:
        for case in plan['cases']:
            meta = json.loads(Path(case['metadata']).read_text())
            assert meta['configuration'] == case['actual_configuration']
            assert {key: meta['layouts']['attention.' + key] for key in ('Q', 'K', 'V', 'gO')} == case['actual_operand_layouts']
            assert meta['configuration']['window'] is None and meta['configuration']['scaling'] == 1. and meta['configuration']['groups'] == 8
            assert sha(case['retained_deterministic_proof']) == case['retained_deterministic_proof_sha256']
            with safe_open(case['arrays'], framework='pt', device='cpu') as capture:
                operands = {key: restore_layout(torch, capture.get_tensor('attention.' + key),
                    meta['layouts']['attention.' + key], 'cuda:0') for key in ('Q', 'K', 'V', 'gO')}
                references = {key: capture.get_tensor('attention.' + key).contiguous() for key in ('Y', 'gQ', 'gK', 'gV')}
            assert all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in operands.values())
            module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=8, layer_idx=5)
            case_result = {'rank': case['rank'], 'tokens': case['tokens'], 'stages': [],
                'original_operand_layouts': case['actual_operand_layouts']}
            result['cases'].append(case_result)
            first = None
            for index in range(2):
                torch.use_deterministic_algorithms(True, warn_only=False)
                assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
                q, k, v = [operands[key].detach().requires_grad_() for key in ('Q', 'K', 'V')]
                began = time.monotonic()
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    output = attention._ReleasedInputsBackward.apply(q, k, v, module,
                        attention.TrainingMask(case['tokens'], None), 0., 1., None, None,
                        {'position_ids': None, 'sliding_window': None})
                if index == 0:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as profile:
                        gradients = torch.autograd.grad(output, (q, k, v), operands['gO'])
                else:
                    gradients = torch.autograd.grad(output, (q, k, v), operands['gO'])
                torch.cuda.synchronize()
                actual = {key: value.detach().cpu().contiguous() for key, value in zip(('Y', 'gQ', 'gK', 'gV'), (output, *gradients))}
                assert all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in actual.values())
                assert all(tuple(x.shape) == tuple(references[key].shape) for key, x in actual.items())
                tensor_hashes = {key: hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest() for key, x in actual.items()}
                proof = args.output / f"rank{case['rank']}-deterministic{index}.safetensors"
                save_file(actual, str(proof))
                stage = {'index': index, 'mode': 'deterministic', 'deterministic_algorithms': True, 'warn_only': False,
                    'proof': str(proof), 'proof_sha256': sha(proof), 'tensor_bytes_sha256': tensor_hashes,
                    'retained_deterministic_proof_sha256': case['retained_deterministic_proof_sha256'],
                    'same_serialized_BF16_values_as_retained_deterministic': sha(proof) == case['retained_deterministic_proof_sha256'],
                    'output_layouts_before_contiguous': {key: {'shape': list(x.shape), 'stride': list(x.stride()), 'dtype': str(x.dtype)}
                        for key, x in zip(('Y', 'gQ', 'gK', 'gV'), (output, *gradients))},
                    'versus_captured_default': {key: difference(torch, x, references[key]) for key, x in actual.items()},
                    'versus_first_deterministic': None if first is None else {key: difference(torch, x, first[key]) for key, x in actual.items()},
                    'largest32_complete_array_disagreement_rows': {key: disagreement_rows(torch, actual[key], references[key], key == 'Y')
                        for key in ('Y', 'gQ')},
                    'sampled_FP64': sampled_fp64(torch, actual, case, plan['policy']),
                    'diagnostic_wall_seconds': time.monotonic() - began, 'performance_comparison': False}
                if index == 0:
                    trace = args.output / f"rank{case['rank']}-deterministic0.chrome.json"
                    profile.export_chrome_trace(str(trace))
                    stage.update({'trace': str(trace), 'trace_sha256': sha(trace), 'kernel_provenance': kernel_provenance(trace, case['tokens'])})
                    first = actual
                    del profile
                case_result['stages'].append(stage)
                del output, gradients, q, k, v
            case_result['same_implementation_repeatability'] = all(m['raw_unequal_elements'] == 0
                for m in case_result['stages'][1]['versus_first_deterministic'].values())
            del operands, references, first, actual
            torch.cuda.empty_cache()
        result['repeatability_pass'] = all(c['same_implementation_repeatability'] for c in result['cases'])
        result['status'] = 'completed'
    except Exception as error:
        result.update({'status': 'failed', 'error': type(error).__name__ + ': ' + str(error)})
        raise
    finally:
        torch.use_deterministic_algorithms(original_flags[0], warn_only=original_flags[1])
        torch.backends.cuda.matmul.allow_tf32 = original_flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_flags[3]
        result.update({'flags_restored': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == original_flags,
            'wall_seconds': time.monotonic() - start, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'max_allocator_reserved_bytes': torch.cuda.max_memory_reserved(), 'max_allocator_allocated_bytes': torch.cuda.max_memory_allocated()})
        write(args.output / 'deterministic-attention.json', result)
        signal.setitimer(signal.ITIMER_REAL, 0)
    assert result['peak_RSS_bytes'] <= plan['budget']['host_RAM_GiB'] * 2 ** 30
    assert result['wall_seconds'] <= plan['budget']['worker_deadline_seconds']
    print(json.dumps({'output': str(args.output), 'repeatability_pass': result['repeatability_pass'], 'numerical_promotion': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'torch_imported': 'torch' in sys.modules, 'output_written': False}))
        return
    assert args.plan is not None and args.output is not None
    plan = admitted(args.plan)
    run(args, plan)


if __name__ == '__main__':
    main()
