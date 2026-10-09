"""Default-off late causal-suffix native/shared-sum/delta accuracy diagnostic."""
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
from sft31_pivot_gq_gang_operation_resume_20261008 import HERE, ROOT, UUID, sha, write, observed_call

FIELDS = ('case', 'target', 'budget', 'cohort', 'policy', 'mathematical_contract',
          'fixture_sha256', 'reference_sha256', 'reference_admission', 'reference_global_RMS',
          'qualification_scope', 'arms', 'repeats')


def admitted(path):
    plan = json.loads(Path(path).read_text())
    assert plan['schema'] == 'sft31_suffix_KV_operation_plan_v1' and plan['dispatch_allowed'] is True
    assert sha(plan['preparation']) == plan['preparation_sha256']
    prep = json.loads(Path(plan['preparation']).read_text())
    for n in FIELDS: assert plan[n] == prep[n], n
    assert plan['target'] == {'physical_GPU': 3, 'UUID': UUID, 'GPU_capability': [8, 9]}
    assert plan['cohort'] == {'KV_head': 1, 'reverse_head_gangs': [[12, 13, 14, 15], [8, 9, 10, 11]],
        'query_extent': [1024, 2047], 'all_key_extent': [0, 2047], 'assessed_key_extent': [1024, 2047], 'all_features': 512}
    assert plan['repeats'] == 2
    assert plan['budget'] == {'CPU_threads': 2, 'host_RAM_GiB': 8, 'GPU_NVML_added_GiB': 4,
        'GPU_allocator_limit_GiB': 3.5, 'worker_seconds': 170, 'external_seconds': 180, 'performance_comparison': False}
    for n, d in prep['source_sha256'].items(): assert plan['source_sha256'][n] == d
    assert plan['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    return plan


def run(args, plan):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError('170s suffix deadline')))
    signal.setitimer(signal.ITIMER_REAL, 170)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID and os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert len(os.sched_getaffinity(0)) == 2
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((3,))
    for inventory in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        for n, d in plan[inventory].items(): assert sha(n) == d, n
    a = plan['reference_admission']; assert sha(a['path']) == a['sha256']
    prior = json.loads(Path(a['path']).read_text())
    assert prior['schema'] == 'sft31_full_KV_FP64_readout_v1' and prior['reference_conditional_checks_pass'] is True
    assert prior['case_rank'] == 3 and prior['tokens'] == 2047 and prior['complete_VJP_qualified'] is False
    assert prior['reference_global_RMS'] == plan['reference_global_RMS']
    assert not args.output.exists(); args.output.mkdir(parents=True)
    snapshots = args.output / 'source_snapshots'; snapshots.mkdir(); source_map = {}
    for i, (n, d) in enumerate(plan['source_sha256'].items()):
        p = snapshots / f'{i:03d}-{Path(n).name}'; shutil.copyfile(n, p); assert sha(p) == d
        source_map[n] = {'snapshot': str(p), 'sha256': d}
    shutil.copyfile(args.plan, args.output / 'executed-plan.json')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    import sft31_suffix_kv_kernel_resume_20261008 as arithmetic
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0) == (8, 9)
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True, warn_only=False); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v4 as native
    stages = []
    try:
        case = plan['case']; metadata = json.loads(Path(case['metadata']).read_text())
        assert metadata['configuration'] == case['actual_configuration']
        assert metadata['configuration']['window'] is None and metadata['configuration']['scaling'] == 1.
        assert {n: metadata['layouts']['attention.' + n] for n in ('Q', 'K', 'V', 'gO')} == case['actual_operand_layouts']
        with safe_open(case['arrays'], framework='pt', device='cpu') as f:
            inputs = {n: restore_layout(torch, f.get_tensor('attention.' + n), case['actual_operand_layouts'][n], 'cuda:0')
                for n in ('Q', 'K', 'V', 'gO')}
        assert all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in inputs.values())
        with safe_open(case['retained_native_proof'], framework='pt', device='cpu') as f:
            retained = {n: f.get_tensor(n) for n in ('Y', 'gQ', 'gK', 'gV')}
        for repeat in range(2):
            outputs = {}; contexts = []
            for index, heads in enumerate(plan['cohort']['reverse_head_gangs']):
                h = heads[0]; prefix = f'gang{index}_'
                q = inputs['Q'][:, h:h+4, 1024:].detach().requires_grad_()
                k = inputs['K'][:, 1:2].detach().float().requires_grad_()
                v = inputs['V'][:, 1:2].detach().float().requires_grad_()
                go = inputs['gO'][:, 1024:, h:h+4].transpose(1, 2)
                observed = []; attend = observed_call(torch, native._attend, observed)
                y = attend(q, k, v, 1024, 0, None, 1.)
                gradients = torch.autograd.grad(y, (q, k, v), go)
                assert len(observed) == 1; context = observed[0]
                assert context['output'].dtype == context['incoming'].dtype == torch.float32
                assert torch.equal(context['incoming'], go.float())
                assert context['kwargs']['dropout_p'] == 0. and context['kwargs']['scale'] == 1.
                assert context['kwargs']['is_causal'] is False
                native_y = y.detach().cpu().contiguous(); native_q = gradients[0].detach().cpu().contiguous()
                assert torch.equal(native_y.view(torch.int16), retained['Y'][:, 1024:, h:h+4].transpose(1, 2).contiguous().view(torch.int16))
                assert torch.equal(native_q.view(torch.int16), retained['gQ'][:, h:h+4, 1024:].contiguous().view(torch.int16))
                outputs.update({prefix + n: x.detach().cpu().contiguous() for n, x in zip(
                    ('native_Y', 'native_gQ', 'native_gK_partial_F32', 'native_gV_partial_F32'), (y, *gradients))})
                for n in ('output', 'incoming'): outputs[prefix + 'SDPA_' + n + '_F32'] = context[n].cpu().contiguous()
                explicit = arithmetic.partials(torch, q.detach(), k.detach(), v.detach(), go, context['output'], context['incoming'], 1024, 0, 1024)
                assert bool((explicit['probability_F32'][..., torch.arange(2047, device=q.device)[None, :] >
                    torch.arange(1024, 2047, device=q.device)[:, None]] == 0).all())
                for n, x in explicit.items(): outputs[prefix + n] = x.detach().cpu().contiguous()
                contexts.append({n: {'shape': list(x.shape), 'stride': list(x.stride()), 'dtype': str(x.dtype)}
                    for n, x in context.items() if n in ('query', 'key', 'value', 'output', 'incoming')})
                del q, k, v, y, gradients, explicit, context, observed
            for output in ('gK', 'gV'):
                parts = [outputs[f'gang{i}_native_{output}_partial_F32'][..., 1024:, :] for i in range(2)]
                for arm, dtype in (('native_F32_shared_sum', torch.float32), ('native_F64_shared_sum_only', torch.float64)):
                    summed = arithmetic.shared_sum(torch, *parts, dtype)
                    outputs[arm + '_' + output + '_precast'] = summed
                    outputs[arm + '_' + output] = summed.to(torch.bfloat16)
                assert torch.equal(outputs['native_F32_shared_sum_' + output].view(torch.int16),
                    retained[output][:, 1:2, 1024:].contiguous().view(torch.int16))
                for delta in ('probability', 'saved_output'):
                    parts = [outputs[f'gang{i}_{delta}_{output}_partial_F32'] for i in range(2)]
                    summed = arithmetic.shared_sum(torch, *parts, torch.float32)
                    name = 'explicit_' + delta + '_delta_' + output
                    outputs[name + '_precast'] = summed; outputs[name] = summed.to(torch.bfloat16)
            assert all(bool(torch.isfinite(x).all()) for x in outputs.values())
            p = args.output / f'suffix-repeat{repeat}.safetensors'; save_file(outputs, str(p))
            stages.append({'repeat': repeat, 'proof': str(p), 'proof_sha256': sha(p), 'finite': True,
                'native_Y_gQ_and_late_KV_retained_bytes_exact': True, 'native_incoming_same_represented_gO': True,
                'causal_masked_probability_exact_zero': True, 'SDPA_saved_context_layouts': contexts,
                'tensor_metadata': {n: {'shape': list(x.shape), 'dtype': str(x.dtype),
                    'bytes_sha256': hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()} for n, x in outputs.items()}})
            del outputs
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1]); torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = before[3]
    torch.cuda.synchronize()
    result = {'schema': 'sft31_suffix_KV_operation_result_v1', 'status': 'completed',
        'plan_sha256': sha(args.plan), 'worker_sha256': sha(__file__), 'target': plan['target'], 'cohort': plan['cohort'],
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases, 'source_snapshots': source_map,
        'stages': stages, 'new_native_SDPA_calls': 4, 'actual_native_CUDA_dP_or_delta_observed': False,
        'complete_VJP_qualified': False, 'training_quality': 'UNMEASURED', 'promotion': False, 'performance_comparison': False,
        'flags_restored': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == before,
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'max_allocator_reserved_bytes': torch.cuda.max_memory_reserved(0)}
    assert result['wall_seconds'] <= 170 and result['peak_RSS_bytes'] <= 8 * 2**30
    assert result['max_allocator_reserved_bytes'] <= 3.5 * 2**30
    write(args.output / 'suffix-kv.json', result); signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'status': 'completed', 'complete_VJP_qualified': False}))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--plan', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--run', action='store_true'); args = p.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'arrays_read': False})); return
    assert args.plan and args.output; run(args, admitted(args.plan))


if __name__ == '__main__': main()
