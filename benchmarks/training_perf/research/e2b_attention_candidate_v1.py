"""Root-queued, model-free attention arithmetic diagnostic on saved operands."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--physical-gpu', type=int, choices=[0, 2], required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    from e2b_actor_density_v1 import inherited_leases, UUIDS, sha, write
    plan = json.loads(args.plan.read_text()); inherited_leases((args.physical_gpu,))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUIDS[args.physical_gpu] and len(os.sched_getaffinity(0)) == 4
    for path, digest in plan['source_sha256'].items(): assert sha(path) == digest
    signal.signal(signal.SIGALRM, lambda *unused: (_ for _ in ()).throw(RuntimeError('40s component budget')))
    signal.setitimer(signal.ITIMER_REAL, 40); began = time.monotonic()
    import torch
    from safetensors.torch import load_file, save_file
    from types import SimpleNamespace
    from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from e2b_attention_candidate_v1_math import fp32_attention, assess
    torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(1.75 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    assert torch.version.git_version == plan['torch_git_version']
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = load_file(plan['operands'], device='cpu'); proof = load_file(plan['reference'], device='cpu')
    q, k, v = [arrays[n].permute(1, 0, 2).contiguous().to('cuda') for n in ('Q16', 'K16', 'V16')]
    g = proof['upstream16'].to('cuda'); flags = ((torch.backends.cuda.matmul, 'allow_tf32'),
        (torch.backends.cudnn, 'allow_tf32'), (torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'),
        (torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction'))
    original = [getattr(owner, name) for owner, name in flags]
    record = {'schema': 'e2b_attention_candidate_v1', 'physical_gpu': args.physical_gpu, 'UUID': UUIDS[args.physical_gpu],
        'GPU_name': torch.cuda.get_device_name(0), 'SM': list(torch.cuda.get_device_capability(0)),
        'queue_CPU_affinity': sorted(os.sched_getaffinity(0)), 'plan_sha256': sha(args.plan),
        'source_capture': 'GPU0/SM120 actual cached query121; execution GPU explicitly recorded; compact cloned layouts',
        'torch_version': torch.__version__, 'torch_git_version': torch.version.git_version,
        'original_precision_flags': original, 'variants': {}, 'full_model_loaded': False,
        'training_quality': 'UNMEASURED', 'density_gate_changed': False, 'performance_claim': False}
    retained = {}
    try:
        for name in ('native_BF16_eager', 'FP32_eager', 'optimized_SDPA'):
            precision = plan['native_precision_flags'] if name == 'native_BF16_eager' else [False] * 4
            for (owner, key), flag in zip(flags, precision): setattr(owner, key, flag)
            qq, kk, vv = [x.detach().clone().requires_grad_() for x in (q, k, v)]
            stage = {'precision_flags': precision}; record['variants'][name] = stage
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profiler:
                    with torch.profiler.record_function(name + '_forward_backward'):
                        if name == 'native_BF16_eager':
                            module = SimpleNamespace(num_key_value_groups=8, head_dim=256, training=False)
                            y, unused = eager_attention_forward(module, qq.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0), None, scaling=1., dropout=0.)
                            y = y.permute(0, 2, 1, 3).squeeze(0)
                        elif name == 'FP32_eager': y = fp32_attention(qq, kk, vv)
                        else:
                            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                                y = torch.nn.functional.scaled_dot_product_attention(qq.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0),
                                    dropout_p=0., is_causal=False, scale=1., enable_gqa=True).squeeze(0)
                        gradients = torch.autograd.grad(y, (qq, kk, vv), g)
                torch.cuda.synchronize(); trace = args.output / (name + '.chrome.json'); profiler.export_chrome_trace(str(trace))
                actual = {n: t.detach().cpu().contiguous() for n, t in zip(('Y', 'gQ', 'gK', 'gV'), (y, *gradients))}
                for n, t in actual.items(): retained[name + '.' + n] = t
                stage.update(status='assessed', metrics={n: assess(t, proof['reference.' + n], proof['magnitude.' + n], proof['bound.' + n]) for n, t in actual.items()},
                    trace=str(trace), trace_sha256=sha(trace), actual_kernels=sorted({event.name for event in profiler.events() if event.device_type == torch.autograd.DeviceType.CUDA}))
                stage['all_forward_backward_cancellation_aware_pass'] = all(m['cancellation_aware_pass'] for m in stage['metrics'].values())
                if name == 'native_BF16_eager': stage['same_capture_forward_bytes'] = bool(torch.equal(actual['Y'], arrays['native_eager_Y16'].transpose(0, 1)))
            except Exception as error:
                stage.update(status='unavailable' if name == 'optimized_SDPA' else 'failed', error=type(error).__name__ + ': ' + str(error))
                if name != 'optimized_SDPA': raise
            finally:
                for (owner, key), flag in zip(flags, original): setattr(owner, key, flag)
        out = args.output / 'candidate-proof.safetensors'; save_file(retained, str(out))
        record.update(status='component_assessed', proof=str(out), proof_sha256=sha(out))
    except Exception as error:
        record.update(status='failed', error=type(error).__name__ + ': ' + str(error)); raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        record.update(worker_seconds=time.monotonic()-began, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            precision_restored=[getattr(owner, key) for owner, key in flags] == original)
        write(args.output / 'attention-candidate.json', record)


if __name__ == '__main__': main()
