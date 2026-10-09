"""Default-off native attention memory stress; not a model or GRPO update."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
POLICY = {'tokens': 9568, 'cases': [[256, 512, 0], [512, None, 4]],
          'modes': ['direct', 'nonreentrant_attention_checkpoint'], 'seed': 731733,
          'synthetic_residency_bytes': 12 * 2**30, 'CPU_threads': 1,
          'host_RAM_bytes': 16 * 2**30, 'GPU_added_cap_MiB': 30000,
          'worker_seconds': 110, 'queue_seconds': 120}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def admit(plan, environment, affinity):
    require(plan.get('dispatch_allowed') is True and plan.get('default_off') is False,
            'Explicit root admission required before framework')
    require(plan['UUID'] == UUID and plan['physical_GPU'] == 0 and plan['policy'] == POLICY,
            'Exact GPU0/9568/native memory policy required')
    require(environment.get('CUDA_VISIBLE_DEVICES') == UUID and len(affinity) == 1,
            'GPU0 only and exactly one inherited CPU required')
    require(plan['quality_or_update_or_model_peak_claim'] is False,
            'This screen cannot certify model peak, quality or update')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned source changed: ' + path)
    for path, entry in plan['runtime_source_sha256'].items():
        require(sha(path) == entry['sha256'] == sha(entry['local_source_copy']),
                'Installed repeat_kv/source changed: ' + path)


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Native memory110s')))
    signal.setitimer(signal.ITIMER_REAL, POLICY['worker_seconds'])
    plan = json.loads(plan_path.read_text())
    admit(plan, os.environ, os.sched_getaffinity(0))
    require(not output.exists(), 'Fresh output required')
    output.mkdir(parents=True)
    write(output / 'executed-plan.json', plan)
    from e2b_actor_density_v1 import inherited_leases, LAB, sample
    from e2b_owner_snapshot_v2 import check_owners
    leases = inherited_leases((0,))
    baseline = sample(LAB)
    require(all(row['type'] == 'G' for row in baseline['gpus'][0]['owners']),
            'No foreign GPU0 compute before CUDA')
    baseline_used = baseline['gpus'][0]['memory_mib']

    def gate():
        snapshot, _ = check_owners(os.getpid(), (0,), baseline, output,
                                   graphics_exception=plan.get('graphics_session'))
        require(snapshot['gpus'][0]['memory_mib'] - baseline_used <= POLICY['GPU_added_cap_MiB'],
                'Actual added GPU0 memory cap exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= POLICY['host_RAM_bytes'],
                'Host RAM cap exceeded')
        require(time.monotonic() - began <= POLICY['worker_seconds'], 'Worker deadline exceeded')
        return snapshot

    gate()
    import torch
    from torch.utils.checkpoint import checkpoint
    import e2b_attention_candidate_v2_integration as native
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb',
            'Original pinned Torch CUDA arithmetic required')
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0),
            'One visible SM120 required')
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(30000 * 2**20 / properties.total_memory)
    flags = ((torch.backends.cuda.matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32'),
             (torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'),
             (torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction'))
    previous = [getattr(owner, name) for owner, name in flags]
    results = []
    try:
        for owner, name in flags:
            setattr(owner, name, False)
        # Materialized independent byte reservation, not fake live model tensors.
        residency = torch.empty(POLICY['synthetic_residency_bytes'], dtype=torch.uint8, device='cuda')
        residency.zero_()
        tokens = POLICY['tokens']
        positions = torch.arange(tokens, device='cuda')
        distance = positions[:, None] - positions[None, :]
        allowed = distance >= 0
        global_mask = torch.full((tokens, tokens), torch.finfo(torch.bfloat16).min,
                                 dtype=torch.bfloat16, device='cuda')
        global_mask.masked_fill_(allowed, 0)
        local_mask = torch.full_like(global_mask, torch.finfo(torch.bfloat16).min)
        local_mask.masked_fill_(allowed & (distance < 512), 0)
        del distance, allowed, positions
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        generator = torch.Generator(device='cuda').manual_seed(POLICY['seed'])
        for dim, window, layer in POLICY['cases']:
            q = torch.randn((1, 8, tokens, dim), generator=generator, dtype=torch.bfloat16,
                            device='cuda', requires_grad=True)
            k = torch.randn((1, 1, tokens, dim), generator=generator, dtype=torch.bfloat16,
                            device='cuda', requires_grad=True)
            v = torch.randn((1, 1, tokens, dim), generator=generator, dtype=torch.bfloat16,
                            device='cuda', requires_grad=True)
            incoming = torch.randn((1, tokens, 8, dim), generator=generator,
                                   dtype=torch.bfloat16, device='cuda')
            module = SimpleNamespace(num_key_value_groups=8, layer_idx=layer)
            mask = (local_mask if window == 512 else global_mask)[None, None]

            def forward(query, key, value):
                return native.attention_forward(module, query, key, value, mask,
                                                dropout=0., scaling=1., softcap=None)[0]

            for mode in POLICY['modes']:
                gate()
                torch.cuda.reset_peak_memory_stats()
                stage_began = time.monotonic()
                observed = forward(q, k, v) if mode == 'direct' else checkpoint(
                    forward, q, k, v, use_reentrant=False)
                torch.cuda.synchronize()
                forward_seconds = time.monotonic() - stage_began
                forward_peak = torch.cuda.max_memory_allocated()
                gradients = torch.autograd.grad(observed, (q, k, v), incoming)
                torch.cuda.synchronize()
                require(all(bool(torch.isfinite(tensor).all()) for tensor in (observed, *gradients)),
                        'Nonfinite generated native attention or local VJP')
                require([list(t.shape) for t in gradients] == [list(q.shape), list(k.shape), list(v.shape)]
                        and all(t.dtype == torch.bfloat16 for t in gradients), 'Original BF16 leaf VJP geometry differs')
                snapshot = gate()
                stage = {'head_dim': dim, 'window': window, 'layer_idx': layer, 'mode': mode,
                         'tokens': tokens, 'generated_operands': True, 'all_outputs_and_leaf_gradients_finite': True,
                         'forward_seconds_diagnostic': forward_seconds,
                         'forward_plus_backward_seconds_diagnostic': time.monotonic() - stage_began,
                         'forward_peak_allocated_bytes': forward_peak,
                         'complete_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                         'complete_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                         'actual_GPU0_used_MiB_after': snapshot['gpus'][0]['memory_mib']}
                results.append(stage)
                write(output / f'{dim}-{mode}.json', stage)
                del observed, gradients
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            del q, k, v, incoming, module, mask
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        # Reservations and both original-shaped masks remain alive for every stage.
        require(residency.numel() == POLICY['synthetic_residency_bytes'], 'Reservation lifetime changed')
        final = gate()
        result = {'schema': 'e2b_graph_resume_native_attention_memory_screen_v1',
                  'status': 'DECLARED_9568_NATIVE_ATTENTION_RESIDENCY_STRESS_COMPLETED',
                  'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
                  'physical_GPU': 0, 'CUDA_VISIBLE_DEVICES': UUID, 'capability': [12, 0],
                  'CPU_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
                  'inherited_leases': list(leases), 'baseline_GPU0_used_MiB': baseline_used,
                  'final_GPU0_used_MiB': final['gpus'][0]['memory_mib'],
                  'synthetic_residency_bytes': residency.numel(), 'stages': results,
                  'worker_seconds': time.monotonic() - began,
                  'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  'retained_actual_QKV_or_incoming_used': False,
                  'whole_model_peak_memory_qualified': False, '12288_ceiling_admitted': False,
                  'numerical_accuracy_qualified': False, 'real_GRPO_update': False,
                  'quality_or_performance_qualified': False, 'automatic_promotion': False}
        write(output / 'memory-screen.json', result)
    finally:
        for (owner, name), value in zip(flags, previous):
            setattr(owner, name, value)
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'status': result['status'], 'stages': len(results), 'seconds': result['worker_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        require(args.plan is not None and args.output is not None, 'Exact admitted plan/output required')
        run(args.plan, args.output)
    else:
        print(json.dumps({'dispatch_allowed': False, 'GPU_calls': 0, 'framework_imports': 0}))
