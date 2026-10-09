"""Default-off exact packed-byte/native-VJP screen; no full-model speed claim."""
import argparse
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, require, read, sha, write

PREP = HERE / 'sft31-packed-gpu-retention-operation-resume-20261008-preparation-v1.json'
ADMITTED = HERE / 'sft31-packed-gpu-retention-operation-resume-20261008-admitted-plan-v2.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0}')
        return
    require(args.plan and args.output and args.plan.resolve() == ADMITTED and not args.output.exists(), 'Exact admitted plan/new output')
    prep, plan = read(PREP), read(args.plan)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Explicit root operation admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected operation: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Root source review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP), review['path']: review['sha256']}, 'Exact operation closure')
    for inventory in ('source_sha256', 'fixture_sha256'):
        for name, digest in plan[inventory].items():
            require(sha(name) == digest, 'Operation source/fixture pin: ' + name)
    require(os.environ['CUDA_VISIBLE_DEVICES'] == plan['target']['UUID'] and len(os.sched_getaffinity(0)) == 1,
            'Leased GPU1 and one CPU')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,))
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GPU operation110s')))
    signal.alarm(110)
    import hashlib
    import torch
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as norms
    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == plan['torch_git'] and torch.cuda.device_count() == 1, 'Pinned installed Torch')
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix('GPU-').lower() == plan['target']['UUID'].removeprefix('GPU-').lower()
            and list(torch.cuda.get_device_capability()) == plan['target']['capability'], 'Actual target UUID/capability')
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / props.total_memory)
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
             torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    require(prior[:2] == (False, False), 'Original native determinism flags')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    args.output.mkdir()
    write(args.output / 'executed-plan.json', plan)
    # These are retained represented operands. Wider projection inputs are
    # explicitly derived byte repetitions, a lifecycle fixture, not model states.
    fixture = load_file(plan['fixture'], device='cpu')
    x, weight, incoming = (fixture[n].to('cuda') for n in ('v.X', 'base.W', 'base.gO'))
    del fixture
    require(tuple(x.shape) == (1, 2047, 5376) and tuple(weight.shape) == (5376, 21504)
            and tuple(incoming.shape) == (1, 1023, 5376), 'Retained represented geometry')
    native.disable_native_marlin_cpu_mirror()
    native.enable_native_marlin_cpu_input_layout_cache()
    header = native.checkpoint_header(native.BASE / 'model.safetensors')
    specs = {}
    for layer in (4, 5):
        for short in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj',
                      'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
            stem = 'model.language_model.layers.' + str(layer) + '.' + short
            if stem + '.weight_packed' not in header:
                continue
            n, kk = header[stem + '.weight_packed']['shape']
            spec = native.make_native_marlin_spec(native.BASE, stem, (n, kk * 8))
            if short.endswith(('q_proj', 'k_proj', 'v_proj')):
                group = tuple('model.language_model.layers.' + str(layer) + '.self_attn.' + name
                              for name in ('q_proj', 'k_proj', 'v_proj'))
                group = tuple(s if s + '.weight_packed' in header else group[1] for s in group)
                counts = [header[s + '.weight_packed']['shape'][0] for s in group]
                offset = 0 if short.endswith('q_proj') else counts[0] if short.endswith('k_proj') else counts[0] + counts[1]
                spec.update(group_stems=group, group_shape=(sum(counts), kk * 8), output_slice=(offset, offset + n))
            elif short.endswith(('gate_proj', 'up_proj')):
                group = tuple('model.language_model.layers.' + str(layer) + '.mlp.' + name for name in ('gate_proj', 'up_proj'))
                count = header[group[0] + '.weight_packed']['shape'][0]
                spec.update(group_stems=group, group_shape=(2 * count, kk * 8), output_slice=(0 if short.endswith('gate_proj') else count, n if short.endswith('gate_proj') else 2 * count))
            specs[layer, short] = spec
    def digest(tensor):
        require(bool(torch.isfinite(tensor).all()), 'Finite representative returned/prepared operand')
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    results, gradients = {}, {}
    try:
        for arm in ('control', 'retain'):
            native.clear_native_marlin_caches()
            hashes, times = {}, []
            with packed_layer_retention(native, norms, arm == 'retain') as (stats, clear):
                for repeat in range(4):
                    started = time.monotonic()
                    for layer in (4, 5, 5, 4):
                        for (owner, short), spec in specs.items():
                            if owner != layer:
                                continue
                            width = spec['shape'][1]
                            xx = x.repeat(1, 1, (width + 5375) // 5376)[..., :width].contiguous()
                            for tile, part in enumerate(xx.split(1024, dim=1)):
                                value = native._native_forward(part, spec)
                                if repeat == 0:
                                    key = str(layer) + ':' + short + ':' + str(tile)
                                    witness = {'Y': digest(value), 'prepared': [digest(t) for t in native._native_prepared(spec, part.device)]}
                                    require(key not in hashes or hashes[key] == witness, 'Same arm representative repeated bytes')
                                    hashes[key] = witness
                                del value
                            norms.clear_native_marlin_gpu_cache()
                            del xx
                    context = SimpleNamespace(needs_input_grad=(True, False, False), saved_tensors=(weight,))
                    grad = native.NativeMarlinFixedBase.backward(context, incoming)[0]
                    require(bool(torch.isfinite(grad).all()) and grad.dtype == torch.bfloat16, 'Finite original BF16 native VJP')
                    clear()
                    torch.cuda.synchronize()
                    if repeat == 0:
                        gradients[arm + '.gI'] = grad.cpu().contiguous()
                    else:
                        times.append(time.monotonic() - started)
                    del grad
                results[arm] = {'hashes': hashes, 'diagnostic_lifecycle_seconds': times, 'stats': dict(stats)}
            results[arm]['methods_restored'] = stats['methods_restored']
        require(results['control']['hashes'] == results['retain']['hashes']
                and torch.equal(gradients['control.gI'].view(torch.uint8), gradients['retain.gI'].view(torch.uint8)),
                'Exact representative prepared/Y/native same-incoming input VJP')
        save_file(gradients, str(args.output / 'same-input-native-VJP.safetensors'))
        write(args.output / 'operation.json', {'status': 'REPRESENTATIVE_BYTES_AND_NATIVE_VJP_EXACT', 'results': results,
            'plan_sha256': sha(ADMITTED), 'proof_sha256': sha(args.output / 'same-input-native-VJP.safetensors'),
            'scope': 'Explicit derived-input projection lifecycle; retained same-BF16 incoming/dense weight native VJP; no full-model speed/quality claim',
            'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'lease_FDs': leases, 'actual_UUID': str(props.uuid),
                'seconds': time.monotonic() - began, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved()}, 'quality_qualified': False, 'promotion': False})
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
        torch.backends.cuda.matmul.allow_tf32 = prior[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior[3]
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prior[4]
        native.clear_native_marlin_caches()
        restored = prior == (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        require(restored and not native._GPU_CACHE and not native._CPU_INPUT_LAYOUT_CACHE, 'Operation flags/caches restored')
        write(args.output / 'cleanup.json', {'flags_restored': restored, 'GPU_cache_empty': True,
            'host_cache_empty': True, 'original_quality_failures_waived': False})


if __name__ == '__main__':
    main()
