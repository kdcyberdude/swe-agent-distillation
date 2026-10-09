"""Default-off one-gang SM89 FP32 cancellation probe; not a complete VJP."""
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
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UUID = 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''): h.update(block)
    return h.hexdigest()


def write(path, data):
    with Path(path).open('x') as stream: json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')


def admitted(path):
    plan = json.loads(Path(path).read_text())
    assert plan['schema'] == 'sft31_pivot_gQ_gang_operation_plan_v1' and plan['dispatch_allowed'] is True
    assert sha(plan['preparation']) == plan['preparation_sha256']
    original = json.loads(Path(plan['preparation']).read_text())
    for key in ('case', 'target', 'budget', 'cohort', 'policy', 'probability_contract',
            'fixture_sha256', 'reference_sha256', 'qualification_scope'):
        assert plan[key] == original[key], key
    assert plan['target'] == {'physical_GPU': 3, 'UUID': UUID, 'GPU_capability': [8, 9]}
    assert plan['cohort'] == {'query_heads': [8, 9, 10, 11], 'KV_head': 1,
        'query_positions': [0, 511, 1023], 'all_features': 512, 'original_query_extent': [0, 1024],
        'original_key_extent': [0, 1024]}
    for source, expected in original['source_sha256'].items(): assert plan['source_sha256'][source] == expected
    assert plan['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    return plan


def observed_call(torch, original, saved):
    class Functional:
        def scaled_dot_product_attention(self, *args, **kwargs):
            result = torch.nn.functional.scaled_dot_product_attention(*args, **kwargs)
            saved.append({'output': result.detach(), 'query': args[0].detach(),
                'key': args[1].detach(), 'value': args[2].detach(), 'kwargs': kwargs})
            index = len(saved) - 1
            def observe(gradient):
                saved[index]['incoming'] = gradient.detach()
                return None
            result.register_hook(observe)
            return result
        def __getattr__(self, name): return getattr(torch.nn.functional, name)
    class Proxy:
        nn = SimpleNamespace(functional=Functional())
        def __getattr__(self, name): return getattr(torch, name)
    scope = {**original.__globals__, 'torch': Proxy()}
    return FunctionType(original.__code__, scope, original.__name__, original.__defaults__, original.__closure__)


def run(args, plan):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('170-second cancellation deadline')))
    signal.setitimer(signal.ITIMER_REAL, 170)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID and len(os.sched_getaffinity(0)) == 2
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((3,))
    for inventory in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        for source, expected in plan[inventory].items(): assert sha(source) == expected, source
    assert not args.output.exists(); args.output.mkdir(parents=True)
    snapshots = args.output / 'source_snapshots'; snapshots.mkdir()
    snapshot_map = {}
    for index, (source, expected) in enumerate(plan['source_sha256'].items()):
        target = snapshots / f'{index:03d}-{Path(source).name}'
        shutil.copyfile(source, target); assert sha(target) == expected
        snapshot_map[source] = {'snapshot': str(target), 'sha256': expected}
    shutil.copyfile(args.plan, args.output / 'executed-plan.json')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    import sft31_pivot_gq_gang_kernel_resume_20261008 as arithmetic
    torch.set_num_threads(2)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0) == (8, 9)
    torch.cuda.set_per_process_memory_fraction(3.5 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v4 as native
    import sft31_causal_singleton_kernel_resume_20261008 as singleton
    case = plan['case']; metadata = json.loads(Path(case['metadata']).read_text())
    assert metadata['configuration'] == case['actual_configuration']
    assert metadata['configuration']['window'] is None and metadata['configuration']['scaling'] == 1.
    assert {k: metadata['layouts']['attention.' + k] for k in ('Q', 'K', 'V', 'gO')} == case['actual_operand_layouts']
    with safe_open(case['arrays'], framework='pt', device='cpu') as capture:
        operands = {k: restore_layout(torch, capture.get_tensor('attention.' + k),
            case['actual_operand_layouts'][k], 'cuda:0') for k in ('Q', 'K', 'V', 'gO')}
    assert all(t.dtype == torch.bfloat16 and bool(torch.isfinite(t).all()) for t in operands.values())
    q0 = operands['Q'][:, 8:12, :1024]
    k0 = operands['K'][:, 1:2, :1024].float()
    v0 = operands['V'][:, 1:2, :1024].float()
    go = operands['gO'][:, :1024, 8:12].transpose(1, 2)
    with safe_open(case['retained_deterministic_proof'], framework='pt', device='cpu') as saved:
        retained = {'Y': saved.get_tensor('Y')[:, :1024, 8:12].transpose(1, 2).contiguous(),
            'gQ': saved.get_tensor('gQ')[:, 8:12, :1024].contiguous()}
    result = {'schema': 'sft31_pivot_gQ_gang_operation_result_v1', 'status': 'running',
        'plan_sha256': sha(args.plan), 'worker_sha256': sha(__file__), 'target': plan['target'],
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases,
        'source_snapshots': snapshot_map, 'cohort': plan['cohort'], 'stages': [],
        'incoming_layout': {'shape': list(go.shape), 'stride': list(go.stride()), 'dtype': str(go.dtype)},
        'probability_contract': plan['probability_contract'], 'full_VJP_qualified': False,
        'training_quality': 'UNMEASURED', 'promotion': False, 'performance_comparison': False}
    try:
        for repeat in range(2):
            outputs, saved = {}, {}
            for mode in ('native', 'singleton'):
                q, k, v = [x.detach().requires_grad_() for x in (q0, k0, v0)]
                observations = []
                attend = observed_call(torch, native._attend, observations)
                if mode == 'singleton':
                    scope = {**singleton.singleton_attend.__globals__, 'original_attend': attend, 'OBSERVATIONS': []}
                    attend = FunctionType(singleton.singleton_attend.__code__, scope,
                        singleton.singleton_attend.__name__, singleton.singleton_attend.__defaults__)
                y = attend(q, k, v, 0, 0, None, 1.)
                gradients = torch.autograd.grad(y, (q, k, v), go)
                assert len(observations) == 1 and observations[0]['output'].dtype == torch.float32
                assert observations[0]['incoming'].dtype == torch.float32
                outputs.update({mode + '_' + n: x.detach().cpu().contiguous()
                    for n, x in zip(('Y', 'gQ', 'gK_partial_F32', 'gV_partial_F32'), (y, *gradients))})
                assert torch.equal(outputs[mode + '_Y'].view(torch.int16), retained['Y'].view(torch.int16))
                if mode == 'native':
                    assert torch.equal(outputs['native_gQ'].view(torch.int16), retained['gQ'].view(torch.int16))
                else: assert bool((outputs['singleton_gQ'][:, :, 0] == 0).all())
                saved[mode] = observations[0]
                for name in ('output', 'incoming'):
                    outputs[mode + '_SDPA_' + name + '_F32'] = observations[0][name].cpu().contiguous()
                del y, gradients, q, k, v
            for name, value in arithmetic.selected_gradients(q0, k0, v0, go, [0, 511, 1023]).items():
                if name == 'pivot': outputs['pivot_indices_I64'] = value.cpu().contiguous()
                else: outputs[name] = value.cpu().contiguous()
            assert all(bool(torch.isfinite(x).all()) for x in outputs.values())
            assert bool((outputs['preproduct_centered_gQ'][:, :, 0] == 0).all())
            proof = args.output / f'gang-repeat{repeat}.safetensors'; save_file(outputs, str(proof))
            result['stages'].append({'repeat': repeat, 'proof': str(proof), 'proof_sha256': sha(proof),
                'finite': True, 'native_local_gQ_retained_bytes_exact': True,
                'native_and_singleton_forward_retained_bytes_exact': True,
                'preproduct_centered_query0_entire_row_exact_zero': True,
                'pivots': outputs['pivot_indices_I64'].tolist(),
                'common_probability_row_sum_F32': outputs['common_probability_F32'].sum(-1).tolist(),
                'tensor_metadata': {name: {'shape': list(x.shape), 'dtype': str(x.dtype),
                    'bytes_sha256': hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()} for name, x in outputs.items()},
                'SDPA_saved_context_layouts': {mode: {name: {'shape': list(x.shape), 'stride': list(x.stride()),
                    'dtype': str(x.dtype)} for name, x in record.items() if name in ('query', 'key', 'value', 'output', 'incoming')}
                    for mode, record in saved.items()}})
            del outputs, saved
        result['status'] = 'completed'
    except Exception as error:
        result.update(status='failed', error=type(error).__name__ + ': ' + str(error)); raise
    finally:
        torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
        torch.backends.cuda.matmul.allow_tf32 = flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flags[3]
        result.update(wall_seconds=time.monotonic() - began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            max_allocator_reserved_bytes=torch.cuda.max_memory_reserved(),
            flags_restored=(torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == flags)
        write(args.output / 'pivot-gang.json', result); signal.setitimer(signal.ITIMER_REAL, 0)
    assert result['wall_seconds'] <= 170 and result['peak_RSS_bytes'] <= 8 * 2 ** 30
    assert result['max_allocator_reserved_bytes'] <= 3.5 * 2 ** 30
    print(json.dumps({'status': result['status'], 'full_VJP_qualified': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true'); args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'output_written': False})); return
    assert args.plan and args.output
    run(args, admitted(args.plan))


if __name__ == '__main__': main()
