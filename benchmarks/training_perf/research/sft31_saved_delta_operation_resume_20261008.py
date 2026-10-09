"""Default-off common-P/dP delta ablation on admitted retained SDPA context."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
from sft31_pivot_gq_gang_operation_resume_20261008 import HERE, ROOT, UUID, sha, write


def delta_outputs(torch, probability, product, key, output, incoming, positions):
    # Mirror attention_backward.cu: transposed gO is made contiguous before delta.
    go = incoming.transpose(1, 2).contiguous()
    y = output.transpose(1, 2)
    full_delta = (go.float() * y.float()).sum(-1).transpose(-2, -1).contiguous()
    deltas = {'probability': (probability * product).sum(-1, keepdim=True),
        'saved_output': full_delta[:, :, positions].unsqueeze(-1)}
    result = {'saved_output_delta_full_F32': full_delta,
        'common_probability_F32': probability, 'common_dP_F32': product}
    singleton = positions.view(1, 1, -1, 1) == 0
    for arm, delta in deltas.items():
        result[arm + '_delta_F32'] = delta
        raw = probability * (product - delta)
        for mode, score in [('raw', raw), ('singleton_semantic', torch.where(singleton, torch.zeros_like(raw), raw))]:
            name = arm + '_' + mode
            gradient = score @ key
            result[name + '_dS_F32'] = score
            result[name + '_gQ_F32'] = gradient
            result[name + '_gQ'] = gradient.to(torch.bfloat16)
    return result


def admitted(path):
    plan = json.loads(Path(path).read_text())
    assert plan['schema'] == 'sft31_saved_delta_operation_plan_v1' and plan['dispatch_allowed'] is True
    assert sha(plan['preparation']) == plan['preparation_sha256']
    prep = json.loads(Path(plan['preparation']).read_text())
    for name in ('case', 'target', 'cohort', 'policy', 'budget', 'delta_contract',
            'capture_admission', 'fixture_sha256', 'reference_sha256', 'qualification_scope', 'retained_context_runtime'):
        assert plan[name] == prep[name], name
    assert plan['target'] == {'physical_GPU': 3, 'UUID': UUID, 'GPU_capability': [8, 9]}
    assert plan['cohort']['query_positions'] == [0, 511, 1023] and plan['cohort']['query_heads'] == [8, 9, 10, 11]
    assert plan['budget'] == {'CPU_threads': 2, 'host_RAM_GiB': 8, 'GPU_NVML_added_GiB': 4,
        'GPU_allocator_limit_GiB': 3.5, 'wall_seconds': 180, 'worker_deadline_seconds': 170,
        'performance_comparison': False}
    for name, digest in prep['source_sha256'].items(): assert plan['source_sha256'][name] == digest
    assert plan['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    return plan


def run(args, plan):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError('170-second delta deadline')))
    signal.setitimer(signal.ITIMER_REAL, 170)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID and len(os.sched_getaffinity(0)) == 2
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((3,))
    for inventory in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        for name, digest in plan[inventory].items(): assert sha(name) == digest, name
    admission = json.loads(Path(plan['capture_admission']['path']).read_text())
    assert sha(plan['capture_admission']['path']) == plan['capture_admission']['sha256']
    assert admission['schema'] == 'sft31_pivot_gQ_gang_readout_v1'
    assert admission['candidate_target_gQ_pass'] is True and admission['complete_VJP_qualified'] is False
    assert not args.output.exists(); args.output.mkdir(parents=True)
    snapshots = args.output / 'source_snapshots'; snapshots.mkdir(); source_map = {}
    for index, (source, digest) in enumerate(plan['source_sha256'].items()):
        target = snapshots / f'{index:03d}-{Path(source).name}'
        shutil.copyfile(source, target); assert sha(target) == digest
        source_map[source] = {'snapshot': str(target), 'sha256': digest}
    shutil.copyfile(args.plan, args.output / 'executed-plan.json')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(2)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0) == (8, 9)
    torch.cuda.set_per_process_memory_fraction(3.5 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True, warn_only=False); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        case = plan['case']; metadata = json.loads(Path(case['metadata']).read_text())
        assert metadata['configuration'] == case['actual_configuration']
        assert metadata['configuration']['window'] is None and metadata['configuration']['scaling'] == 1.
        context = json.loads(Path(plan['retained_context_runtime']).read_text())['stages'][0]
        assert context['proof_sha256'] == plan['fixture_sha256'][case['context_proof']]
        wanted = {'shape': [1, 4, 1024, 512], 'stride': [2097152, 512, 2048, 1], 'dtype': 'torch.float32'}
        assert context['SDPA_saved_context_layouts']['native']['output'] == wanted
        assert context['SDPA_saved_context_layouts']['native']['incoming'] == wanted
        with safe_open(case['context_proof'], framework='pt', device='cpu') as retained:
            p = retained.get_tensor('common_probability_F32').to('cuda:0')
            product = retained.get_tensor('uncentered_dP_F32').to('cuda:0')
            y = retained.get_tensor('native_SDPA_output_F32').transpose(1, 2).contiguous().transpose(1, 2).to('cuda:0')
            go = retained.get_tensor('native_SDPA_incoming_F32').transpose(1, 2).contiguous().transpose(1, 2).to('cuda:0')
            original_control = retained.get_tensor('explicit_uncentered_gQ')
        assert tuple(y.stride()) == tuple(go.stride()) == tuple(wanted['stride'])
        with safe_open(case['arrays'], framework='pt', device='cpu') as retained:
            key = retained.get_tensor('attention.K')[:, 1:2, :1024].float().to('cuda:0')
        assert p.shape == product.shape == (1, 4, 3, 1024) and key.shape == (1, 1, 1024, 512)
        positions = torch.tensor(plan['cohort']['query_positions'], device='cuda:0', dtype=torch.int64)
        stages = []
        for repeat in range(2):
            tensors = delta_outputs(torch, p, product, key, y, go, positions)
            assert all(bool(torch.isfinite(t).all()) for t in tensors.values())
            assert torch.equal(tensors['probability_raw_gQ'].cpu().view(torch.int16), original_control.view(torch.int16))
            for arm in ('probability', 'saved_output'):
                assert bool((tensors[arm + '_singleton_semantic_dS_F32'][:, :, 0] == 0).all())
                assert bool((tensors[arm + '_singleton_semantic_gQ'][:, :, 0] == 0).all())
            exported = {name: t.detach().cpu().contiguous() for name, t in tensors.items()}
            path = args.output / f'delta-repeat{repeat}.safetensors'; save_file(exported, str(path))
            stages.append({'repeat': repeat, 'proof': str(path), 'proof_sha256': sha(path), 'finite': True,
                'probability_control_prior_bytes_exact': True, 'singleton_dS_geometry_zero': True,
                'tensor_metadata': {name: {'shape': list(t.shape), 'dtype': str(t.dtype),
                    'bytes_sha256': __import__('hashlib').sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}
                    for name, t in exported.items()}})
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1]); torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = before[3]
    torch.cuda.synchronize()
    result = {'schema': 'sft31_saved_delta_operation_result_v1', 'status': 'completed',
        'plan_sha256': sha(args.plan), 'worker_sha256': sha(__file__), 'target': plan['target'], 'cohort': plan['cohort'],
        'delta_contract': plan['delta_contract'], 'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases,
        'source_snapshots': source_map, 'stages': stages, 'saved_context_logical_strides': wanted['stride'],
        'actual_native_CUDA_dP_or_delta_observed': False, 'new_SDPA_calls': 0, 'complete_VJP_qualified': False,
        'training_quality': 'UNMEASURED', 'promotion': False, 'performance_comparison': False,
        'flags_restored': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) == before,
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'max_allocator_reserved_bytes': torch.cuda.max_memory_reserved(0)}
    assert result['wall_seconds'] <= 170 and result['peak_RSS_bytes'] <= 8 * 2 ** 30
    write(args.output / 'saved-delta.json', result); signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'status': result['status'], 'new_SDPA_calls': 0, 'complete_VJP_qualified': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'Torch_imported': 'torch' in sys.modules, 'arrays_read': False})); return
    assert args.plan and args.output
    run(args, admitted(args.plan))


if __name__ == '__main__': main()
