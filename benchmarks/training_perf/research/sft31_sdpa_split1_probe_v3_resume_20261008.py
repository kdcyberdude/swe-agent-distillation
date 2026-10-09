"""Default-off native SDPA key-split diagnostic on retained represented inputs.

The local arm changes only num_splits_key in the pinned native backward route.
Original attention8 forward, BF16 leaf casts, reverse traversal and CPU KV
accumulation remain in use. No model, optimizer or training-quality claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'sft31-sdpa-split1-resume-20261008-preparation-v3.json'
ADMITTED = HERE / 'sft31-sdpa-split1-resume-20261008-admitted-plan-v4.json'
ARMS = ['default', 'scoped_determinism', 'local_split1']
TARGET = {'physical_GPU': 1, 'UUID': 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', 'capability': [12, 0]}
BUDGET = {'CPU_threads': 1, 'host_RAM_GiB': 16, 'GPU_memory_MiB': 4096,
          'allocator_GiB': 3.5, 'worker_seconds': 110, 'queue_seconds': 120}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


SCALED_SCHEMA = ('aten::_scaled_dot_product_efficient_attention_backward(Tensor grad_out_, Tensor query, '
    'Tensor key, Tensor value, Tensor attn_bias, Tensor out, Tensor logsumexp, Tensor philox_seed, '
    'Tensor philox_offset, float dropout_p, bool[4] grad_input_mask, bool is_causal=False, *, '
    'float? scale=None) -> (Tensor, Tensor, Tensor, Tensor)')


def bind_scaled_backward(grad_out_, query, key, value, attn_bias, out, logsumexp,
                         philox_seed, philox_offset, dropout_p, grad_input_mask,
                         is_causal=False, *, scale=None):
    """Bind the exact installed schema; dispatcher may omit default False."""
    return (grad_out_, query, key, value, attn_bias, out, logsumexp, philox_seed,
            philox_offset, dropout_p, grad_input_mask, is_causal), {'scale': scale}


def canonical_scaled_backward(args, kwargs):
    try:
        bound, keywords = bind_scaled_backward(*args, **kwargs)
    except TypeError as error:
        raise ValueError('Pinned native backward signature: positional=' + str(len(args))
                         + ' keyword_names=' + str(sorted(kwargs))) from error
    require(bound[9] == 0.0 and list(bound[10]) == [True, True, True, False]
            and bound[11] is False and keywords['scale'] == 1.0,
            'Original explicit-mask/scale/GQA derivative')
    return bound, keywords


def native_split1(torch, args, kwargs):
    """Exact pinned C++ scaled-backward argument mapping, local split=1."""
    args, kwargs = canonical_scaled_backward(args, kwargs)
    go, q, k, v, bias, out, lse, seed, offset, dropout, mask, causal = args
    require(dropout == 0.0 and list(mask) == [True, True, True, False]
            and causal is False and kwargs.get('scale') == 1.0, 'Original explicit-mask/scale/GQA derivative')
    result = torch.ops.aten._efficient_attention_backward.default(
        go.transpose(1, 2), q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        bias, out.transpose(1, 2), None, None, q.shape[2], k.shape[2], lse,
        dropout, seed, offset, 0, False, scale=1.0, num_splits_key=1)
    return (*[x.transpose(1, 2) for x in result[:3]], result[3])

def admission(path):
    require(path.resolve() == ADMITTED, 'Exact root operation path')
    plan, prep = read(path), read(PREP)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Root source admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected preparation field: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Root review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
                                    review['path']: review['sha256']}, 'Exact source closure')
    for inventory in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        for name, digest in plan[inventory].items():
            require(sha(name) == digest, 'Pinned operand/source/reference: ' + name)
    require(plan['target'] == TARGET and plan['budget'] == BUDGET and plan['arms'] == ARMS,
            'Fixed target/resource/protocol')
    return plan


def run(plan, output):
    began = time.monotonic()
    require(not output.exists() and len(os.sched_getaffinity(0)) == 1
            and os.environ['CUDA_VISIBLE_DEVICES'] == TARGET['UUID']
            and os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Exclusive output/CPU/GPU1 environment')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,))
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_sdpa_replay_v1 import restore_layout
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as attention
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == plan['torch_git'] and torch.cuda.device_count() == 1
            and list(torch.cuda.get_device_capability()) == TARGET['capability'], 'Pinned installed Torch/SM120')
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix('GPU-').lower() == TARGET['UUID'].removeprefix('GPU-').lower(), 'Actual UUID')
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / props.total_memory)
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    require(previous[:2] == (False, False), 'Original default deterministic flags required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    fixture, metadata = plan['fixture'], read(plan['fixture']['metadata'])
    require(metadata['configuration'] == fixture['configuration'], 'Original represented configuration')
    operands, witnesses = {}, {}
    with safe_open(fixture['arrays'], framework='pt', device='cpu') as capture:
        for name in ('Q', 'K', 'V', 'gO'):
            cpu = capture.get_tensor('attention.' + name)
            layout = metadata['layouts']['attention.' + name]
            device = restore_layout(torch, cpu, layout, 'cuda:0')
            digest = hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            require(digest == hashlib.sha256(device.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(), 'Represented input bytes')
            operands[name] = device
            witnesses[name] = {'shape': list(device.shape), 'stride': list(device.stride()),
                               'storage_offset': device.storage_offset(), 'sha256': digest, 'restored_exact': True}
    q, k, v, go = (operands['Q'][:, 8:16], operands['K'][:, 1:2],
                    operands['V'][:, 1:2], operands['gO'][:, :, 8:16])
    module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=8, layer_idx=5)
    scaled = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default
    require(str(scaled._schema) == SCALED_SCHEMA, 'Exact installed scaled backward schema')
    records, timings = [], {arm: [] for arm in ARMS}

    class ObservedBackward(TorchDispatchMode):
        def __init__(self, arm, capture):
            self.arm, self.capture, self.calls, self.raw = arm, capture, [], {}
            self.consumed, self.signatures = [], []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is not scaled:
                return func(*args, **kwargs)
            canonical, _ = canonical_scaled_backward(args, kwargs)
            self.signatures.append({'positional_count': len(args), 'keyword_names': sorted(kwargs)})
            if self.capture:
                consumed = {}
                for name, tensor in zip(('gO', 'Q', 'K', 'V'), canonical[:4]):
                    cpu = tensor.detach().cpu().contiguous()
                    require(tensor.dtype == torch.float32 and bool(torch.isfinite(cpu).all()), 'Actual finite F32 native input')
                    consumed[name] = {'shape': list(tensor.shape), 'stride': list(tensor.stride()),
                        'storage_offset': tensor.storage_offset(), 'dtype': str(tensor.dtype),
                        'sha256': hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(), 'finite': True}
                self.consumed.append(consumed)
            result = native_split1(torch, args, kwargs) if self.arm == 'local_split1' else func(*args, **kwargs)
            index = len(self.calls)
            self.calls.append({'query_shape': list(canonical[1].shape), 'key_shape': list(canonical[2].shape),
                               'query_dtype': str(canonical[1].dtype), 'local_splits': 1 if self.arm == 'local_split1' else None})
            if self.capture:
                self.raw[f'raw{index}.gQ_F32'] = result[0].detach().cpu().contiguous()
            return result

    def operation(arm, capture=False):
        torch.use_deterministic_algorithms(arm == 'scoped_determinism', warn_only=False)
        qq, kk, vv = [x.detach().requires_grad_() for x in (q, k, v)]
        observer = ObservedBackward(arm, capture)
        with observer:
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                yy = attention._ReleasedInputsBackward.apply(qq, kk, vv, module,
                    attention.TrainingMask(2047, None), 0.0, 1.0, None, None,
                    {'position_ids': None, 'sliding_window': None})
            gradients = torch.autograd.grad(yy, (qq, kk, vv), go)
        require(observer.calls == [
            {'query_shape': [1, 4, 1023, 512], 'key_shape': [1, 4, 2047, 512], 'query_dtype': 'torch.float32', 'local_splits': 1 if arm == 'local_split1' else None},
            {'query_shape': [1, 4, 1023, 512], 'key_shape': [1, 4, 2047, 512], 'query_dtype': 'torch.float32', 'local_splits': 1 if arm == 'local_split1' else None},
            {'query_shape': [1, 4, 1024, 512], 'key_shape': [1, 4, 1024, 512], 'query_dtype': 'torch.float32', 'local_splits': 1 if arm == 'local_split1' else None},
            {'query_shape': [1, 4, 1024, 512], 'key_shape': [1, 4, 1024, 512], 'query_dtype': 'torch.float32', 'local_splits': 1 if arm == 'local_split1' else None}], 'Original reverse1024/4head native backward route')
        torch.cuda.synchronize()
        return (yy, *gradients), observer

    report = {'schema': 'sft31_native_sdpa_local_split1_probe_v1', 'status': 'RUNNING',
              'plan_sha256': sha(ADMITTED), 'native_scaled_backward_schema': str(scaled._schema), 'input_witnesses': witnesses, 'records': records, 'timings': timings,
              'training_calls': 0, 'optimizer_calls': 0, 'whole_model_cause_proved': False,
              'training_quality_qualified': False, 'full_TC_gradient_qualified': False, 'promotion': False}
    try:
        for arm in ARMS:
            values, _ = operation(arm)
            del values
        # Timings contain the entire original API, including all packing,
        # recomputed forward, offload/restore, native backward and CPU KV sums.
        # Capture and profiler costs belong to separate diagnostic executions.
        for repeat in range(3):
            for arm in ARMS:
                start = time.monotonic()
                values, _ = operation(arm)
                timings[arm].append(time.monotonic() - start)
                del values
        for repeat in range(3):
            for arm in ARMS:
                if repeat == 0:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA]) as profile:
                        values, observer = operation(arm, capture=True)
                    trace = output / f'{arm}.chrome.json'
                    profile.export_chrome_trace(str(trace))
                else:
                    values, observer = operation(arm)
                tensors = {name: value.detach().cpu().contiguous() for name, value in zip(('Y', 'gQ', 'gK', 'gV'), values)}
                tensors.update(observer.raw)
                require(all(bool(torch.isfinite(x).all()) for x in tensors.values()), 'Finite full returned/raw gradients')
                proof = output / f'{arm}-repeat{repeat}.safetensors'
                save_file(tensors, str(proof))
                records.append({'arm': arm, 'repeat': repeat, 'proof': str(proof), 'proof_sha256': sha(proof),
                    'calls': observer.calls, 'dispatch_signatures': observer.signatures, 'consumed_F32_input_witnesses': observer.consumed, 'tensor_sha256': {name: hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest() for name, x in tensors.items()},
                    'trace': {'path': str(trace), 'sha256': sha(trace)} if repeat == 0 else None})
                del values, observer, tensors
        report['status'] = 'COMPLETED_SAME_INPUT_THREE_ARM_OPERATION'
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cuda.matmul.allow_tf32 = previous[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous[3]
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = previous[4]
        report['flags_restored'] = previous == (
            torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        report['resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'lease_FDs': list(leases),
            'actual_UUID': str(props.uuid), 'capability': list(torch.cuda.get_device_capability()),
            'Torch_threads': torch.get_num_threads(), 'Torch_interop_threads': torch.get_num_interop_threads(),
            'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'allocated_bytes': torch.cuda.max_memory_allocated(), 'reserved_bytes': torch.cuda.max_memory_reserved()}
        write(output / 'split1-probe.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0}')
        return
    plan = admission(args.plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('SDPA110seconds')))
    signal.alarm(110)
    run(plan, args.output.resolve())


if __name__ == '__main__':
    main()
