"""Default-off retained-input singleton semantic screen; no training or timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGETS = {
    1: ('GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', [12, 0]),
    3: ('GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7', [8, 9]),
}
POLICY = {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6,
    'row_rmse_multiplier': .0045}
SEQUENCE = ['native', 'native', 'singleton', 'singleton']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''): h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def admitted(path):
    plan = json.loads(Path(path).read_text())
    assert plan['schema'] == 'sft31_causal_singleton_operation_resume_20261008_v2'
    assert plan['dispatch_allowed'] is True, 'Root admission is required before framework/CUDA'
    preparation = Path(plan['preparation'])
    assert sha(preparation) == plan['preparation_sha256']
    original = json.loads(preparation.read_text())
    assert original['dispatch_allowed'] is False
    for key in ('cases', 'sequence', 'policy', 'budget', 'target', 'fixture_sha256',
            'reference_sha256', 'native_strict_failures_preserved', 'qualification_scope', 'forward_contract_policy'):
        assert plan[key] == original[key], key
    target = plan['target']
    assert (target['UUID'], target['GPU_capability']) == TARGETS[target['physical_GPU']]
    assert plan['budget'] == {'CPU_threads': 2, 'host_RAM_GiB': 8,
        'GPU_NVML_added_GiB': 4, 'GPU_allocator_limit_GiB': 3.5,
        'wall_seconds': 180, 'worker_deadline_seconds': 170,
        'performance_comparison': False, 'exclude_GPU6': True}
    assert plan['policy'] == POLICY and plan['sequence'] == SEQUENCE
    assert plan['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    for source, digest in original['source_sha256'].items():
        assert plan['source_sha256'][source] == digest
    return plan


def forward_contract(physical, mode, same_device_native_equal, retained_equal):
    assert same_device_native_equal, 'Candidate/repeat forward differs from fresh same-device native'
    if physical == 3 and mode == 'native':
        assert retained_equal, 'Same-architecture native forward differs from retained stage2'
    return {'same_device_native_forward_bytes_exact': same_device_native_equal,
        'retained_forward_bytes_exact': retained_equal,
        'retained_forward_is_gate': physical == 3 and mode == 'native'}


def fixed_reference_metrics(actual, case, policy):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import metrics
    with np.load(case['FP64_proof']) as proof:
        rows, heads = proof['rows'].tolist(), proof['heads'].tolist()
        references = {'gQ': proof['reference64'], 'Y': proof['forward64']}
    assert rows == case['fixed_reference_rows'] and heads == case['reference_heads']
    results = {}
    for name, reference in references.items():
        tensor = actual[name][0].transpose(0, 1) if name == 'Y' else actual[name][0]
        represented = tensor[heads][:, rows].float().numpy().astype(np.float64)
        report, element_failures, row_failures = metrics(reference, represented, rows, heads, policy)
        report.update({'exact_zero_reference_row_failures': int(np.sum(row_failures &
            (np.linalg.norm(reference, axis=-1) == 0))), 'reference_rows': rows,
            'reference_heads': heads, 'policy_changed': False})
        results[name] = report
    return results


def run(args, plan):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('170-second operation deadline')))
    signal.setitimer(signal.ITIMER_REAL, 170)
    target = plan['target']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == target['UUID']
    assert len(os.sched_getaffinity(0)) == 2
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((target['physical_GPU'],))
    for inventory in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        for path, digest in plan[inventory].items(): assert sha(path) == digest, path
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    snapshots = args.output / 'source_snapshots'; snapshots.mkdir()
    source_snapshots = {}
    for index, (path, digest) in enumerate(plan['source_sha256'].items()):
        snapshot = snapshots / f'{index:03d}-{Path(path).name}'
        shutil.copyfile(path, snapshot); assert sha(snapshot) == digest
        source_snapshots[path] = {'snapshot': str(snapshot), 'sha256': digest}
    shutil.copyfile(args.plan, args.output / 'executed-plan.json')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout, difference, disagreement_rows
    torch.set_num_threads(2)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert list(torch.cuda.get_device_capability(0)) == target['GPU_capability']
    actual_UUID = subprocess.check_output(['nvidia-smi', '-i', target['UUID'],
        '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=5).strip()
    assert actual_UUID == target['UUID']
    torch.cuda.set_per_process_memory_fraction(3.5 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    prior_flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as native
    import sft31_causal_singleton_kernel_resume_20261008 as candidate
    assert native.QUERY_CHUNK == candidate.QUERY_CHUNK == 1024
    assert native.BACKWARD_QUERY_HEAD_CHUNK == candidate.BACKWARD_QUERY_HEAD_CHUNK == 4
    assert candidate.SingletonBackward.forward is native._ReleasedInputsBackward.forward
    result = {'schema': 'sft31_causal_singleton_operation_result_v2', 'status': 'running',
        'plan_sha256': sha(args.plan), 'worker_sha256': sha(__file__), 'target': target,
        'actual_UUID': actual_UUID, 'GPU_capability': list(torch.cuda.get_device_capability(0)),
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases,
        'source_snapshots': source_snapshots, 'cases': [], 'source_fork':
        'Original attention8 forward inherited; original backward AST differs only at attend call.',
        'original_full_gradient_gate_changed': False, 'native_strict_failures_preserved': True,
        'full_gK_gV_FP64_assessed': False, 'complete_VJP_qualified': False,
        'training_quality': 'UNMEASURED', 'performance_comparison': False, 'promotion': False}
    try:
        for case in plan['cases']:
            meta = json.loads(Path(case['metadata']).read_text())
            assert meta['configuration'] == case['actual_configuration']
            assert {key: meta['layouts']['attention.' + key] for key in ('Q', 'K', 'V', 'gO')} == case['actual_operand_layouts']
            assert meta['configuration']['window'] is None and meta['configuration']['scaling'] == 1.
            assert meta['configuration']['groups'] == 8
            with safe_open(case['arrays'], framework='pt', device='cpu') as saved:
                operands = {key: restore_layout(torch, saved.get_tensor('attention.' + key),
                    case['actual_operand_layouts'][key], 'cuda:0') for key in ('Q', 'K', 'V', 'gO')}
            assert all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in operands.values())
            with safe_open(case['retained_deterministic_proof'], framework='pt', device='cpu') as saved:
                retained = {key: saved.get_tensor(key) for key in ('Y', 'gQ', 'gK', 'gV')}
            module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=8, layer_idx=5)
            entry = {'rank': case['rank'], 'tokens': case['tokens'], 'stages': [],
                'original_operand_layouts': case['actual_operand_layouts'],
                'prior_native_FP64_failures': case['retained_strict_FP64']}
            result['cases'].append(entry)
            first = {}
            for index, mode in enumerate(SEQUENCE):
                q, k, v = [operands[key].detach().requires_grad_() for key in ('Q', 'K', 'V')]
                implementation = native._ReleasedInputsBackward if mode == 'native' else candidate.SingletonBackward
                candidate.OBSERVATIONS.clear()
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    output = implementation.apply(q, k, v, module, native.TrainingMask(case['tokens'], None),
                        0., 1., None, None, {'position_ids': None, 'sliding_window': None})
                gradients = torch.autograd.grad(output, (q, k, v), operands['gO'])
                torch.cuda.synchronize()
                actual = {name: tensor.detach().cpu().contiguous()
                    for name, tensor in zip(('Y', 'gQ', 'gK', 'gV'), (output, *gradients))}
                assert all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in actual.values())
                assert all(actual[key].shape == retained[key].shape for key in actual)
                retained_forward_equal = torch.equal(actual['Y'].view(torch.int16), retained['Y'].view(torch.int16))
                native_forward = first.get('native', actual)['Y']
                forward_witness = forward_contract(target['physical_GPU'], mode,
                    torch.equal(actual['Y'].view(torch.int16), native_forward.view(torch.int16)), retained_forward_equal)
                zero_query = bool((actual['gQ'][:, :, 0].view(torch.int16).bitwise_and(0x7fff) == 0).all())
                observations = list(candidate.OBSERVATIONS)
                if mode == 'singleton':
                    assert zero_query
                    assert len(observations) == 8 * ((case['tokens'] + 1023) // 1024)
                    assert sum(o['singleton'] for o in observations) == 8
                    assert all(o['query_shape'][1] == 4 and o['key_shape'][1] == 1 for o in observations)
                proof = args.output / f"rank{case['rank']}-{mode}{index % 2}.safetensors"
                save_file(actual, str(proof))
                stage = {'index': index, 'mode': mode, 'proof': str(proof), 'proof_sha256': sha(proof),
                    'full_output_finite': True, **forward_witness,
                    'singleton_gQ_entire_row_exact_zero': zero_query,
                    'native_attention_call_observations': observations,
                    'tensor_bytes_sha256': {key: hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()
                        for key, x in actual.items()},
                    'versus_retained_stage2': {key: difference(torch, x, retained[key]) for key, x in actual.items()},
                    'same_mode_repeat': None if mode not in first else
                        {key: difference(torch, x, first[mode][key]) for key, x in actual.items()},
                    'largest32_complete_array_disagreement_rows': {key: disagreement_rows(torch, actual[key], retained[key], key == 'Y')
                        for key in actual}, 'fixed_FP64': fixed_reference_metrics(actual, case, POLICY)}
                if mode not in first: first[mode] = actual
                entry['stages'].append(stage)
                del output, gradients, q, k, v, actual
            del operands, retained, first
            torch.cuda.empty_cache()
        result['status'] = 'completed'
    except Exception as error:
        result.update({'status': 'failed', 'error': type(error).__name__ + ': ' + str(error)})
        raise
    finally:
        torch.use_deterministic_algorithms(prior_flags[0], warn_only=prior_flags[1])
        torch.backends.cuda.matmul.allow_tf32 = prior_flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior_flags[3]
        result.update({'flags_restored': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == prior_flags,
            'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'max_allocator_allocated_bytes': torch.cuda.max_memory_allocated(),
            'max_allocator_reserved_bytes': torch.cuda.max_memory_reserved()})
        write(args.output / 'singleton-attention.json', result)
        signal.setitimer(signal.ITIMER_REAL, 0)
    assert result['peak_RSS_bytes'] <= 8 * 2 ** 30 and result['wall_seconds'] <= 170
    assert result['max_allocator_reserved_bytes'] <= 3.5 * 2 ** 30
    print(json.dumps({'output': str(args.output), 'status': result['status'], 'complete_VJP_qualified': False}))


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
    run(args, admitted(args.plan))


if __name__ == '__main__':
    main()
