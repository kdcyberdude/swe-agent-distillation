"""Default-off unchanged attention8 component repeatability; root queue only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UUID = 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''): digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); start = time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID
    plan = json.loads(args.plan.read_text())
    assert plan['schema'] == 'sft31_actual_sdpa_repeatability_plan_v1'
    for path, digest in plan['source_sha256'].items(): assert sha(path) == digest
    from e2b_actor_density_v1 import inherited_leases
    inherited_leases((3,))
    assert len(os.sched_getaffinity(0)) == 4
    signal.signal(signal.SIGALRM, lambda *args: (_ for _ in ()).throw(RuntimeError('40-second component deadline')))
    signal.setitimer(signal.ITIMER_REAL, 40)
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(4)
    assert torch.version.git_version == plan['torch_git_version']
    torch.cuda.set_per_process_memory_fraction(3.25 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as attention
    assert attention.QUERY_CHUNK == 1024 and attention.BACKWARD_QUERY_HEAD_CHUNK == 4
    args.output.mkdir(parents=True, exist_ok=True)
    previous_determinism = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    result = {'schema': 'sft31_actual_sdpa_repeatability_readout_v1', 'physical_GPU': 3,
        'CUDA_visible_UUID': UUID, 'source_capture_GPU_ranks': [2, 3], 'plan_sha256': sha(args.plan),
        'queue_admitted_CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_name': torch.cuda.get_device_name(0),
        'CUDA_capability': list(torch.cuda.get_device_capability(0)),
        'source_sha256': plan['source_sha256'], 'cases': [], 'status': 'running',
        'scope': 'Same represented operands and unchanged attention8 source/traversal/save_on_cpu(pin_memory=False); standalone GPU3 execution cannot reproduce whole-model allocator/concurrency/lifetime. Profiler perturbs scheduling. No training/performance/quality claim.'}
    try:
        for case in plan['cases']:
            path, metadata = Path(case['arrays']), json.loads(Path(case['metadata']).read_text())
            with safe_open(str(path), framework='pt', device='cpu') as capture:
                operands = {key: restore_layout(torch, capture.get_tensor('attention.' + key),
                    metadata['layouts']['attention.' + key], 'cuda:0') for key in ('Q', 'K', 'V', 'gO')}
                references = {key: capture.get_tensor('attention.' + key) for key in ('Y', 'gQ', 'gK', 'gV')}
            module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=8, layer_idx=5)
            stages, first, latest_default = [], None, None
            result['cases'].append({'rank': case['rank'], 'tokens': case['tokens'],
                'original_layouts': {key: metadata['layouts']['attention.' + key] for key in ('Q', 'K', 'V', 'gO')},
                'stages': stages})
            for index, mode in enumerate(plan['sequence']):
                deterministic = mode == 'deterministic'
                torch.use_deterministic_algorithms(deterministic, warn_only=False)
                q, k, v = [operands[key].detach().requires_grad_() for key in ('Q', 'K', 'V')]
                began = time.monotonic(); stage = {'index': index, 'mode': mode,
                    'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
                try:
                    with torch.autograd.graph.save_on_cpu(pin_memory=False):
                        output = attention._ReleasedInputsBackward.apply(q, k, v, module,
                            attention.TrainingMask(case['tokens'], None), 0., 1., None, None,
                            {'position_ids': None, 'sliding_window': None})
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profile:
                        gradients = torch.autograd.grad(output, (q, k, v), operands['gO'])
                    torch.cuda.synchronize()
                    actual = {key: value.detach().cpu().contiguous() for key, value in zip(('Y', 'gQ', 'gK', 'gV'), (output, *gradients))}
                    assert all(torch.isfinite(t).all() for t in actual.values())
                    proof = args.output / f"rank{case['rank']}-stage{index}.safetensors"; save_file(actual, str(proof))
                    trace = args.output / f"rank{case['rank']}-stage{index}.chrome.json"; profile.export_chrome_trace(str(trace))
                    stage.update({'status': 'completed', 'proof': str(proof), 'proof_sha256': sha(proof),
                        'trace': str(trace), 'trace_sha256': sha(trace),
                        'versus_captured_control': {key: difference(torch, value, references[key]) for key, value in actual.items()},
                        'versus_first_replay': None if first is None else {key: difference(torch, value, first[key]) for key, value in actual.items()},
                        'versus_previous_default': None if latest_default is None else {key: difference(torch, value, latest_default[key]) for key, value in actual.items()},
                        'actual_kernel_names': sorted({event.name for event in profile.events() if 'fmha_' in event.name})})
                    if first is None: first = actual
                    if not deterministic: latest_default = actual
                    del output, gradients, profile
                except Exception as error:
                    stage.update({'status': 'rejected', 'error': type(error).__name__ + ': ' + str(error)})
                    if not deterministic: raise
                finally:
                    stage['diagnostic_wall_seconds'] = time.monotonic() - began; stages.append(stage)
            del operands, references, first, latest_default, q, k, v
            torch.cuda.empty_cache()
        result['status'] = 'completed'
    except Exception as error:
        result.update({'status': 'failed', 'error': type(error).__name__ + ': ' + str(error)})
        raise
    finally:
        torch.use_deterministic_algorithms(previous_determinism[0], warn_only=previous_determinism[1])
        signal.setitimer(signal.ITIMER_REAL, 0)
        result.update({'wall_seconds': time.monotonic() - start,
            'max_allocator_reserved_bytes': torch.cuda.max_memory_reserved(),
            'max_allocator_allocated_bytes': torch.cuda.max_memory_allocated(),
            'determinism_restored': (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()) == previous_determinism,
            'FP64_source_reference': plan['FP64_source_reference'], 'original_full_gradient_gate_changed': False,
            'training_quality': 'UNMEASURED'})
        write(args.output / 'sdpa-replay.json', result)


if __name__ == '__main__': main()
