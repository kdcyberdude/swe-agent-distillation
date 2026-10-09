"""Held targeted hot-cache lifecycle screen; original native arithmetic only."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
PREP = HERE / (PREFIX + 'operation-preparation-v2.json')
ADMITTED = HERE / (PREFIX + 'operation-admitted-plan-v2.json')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output and args.plan.resolve() == ADMITTED and not args.output.exists(),
            'Exact admitted plan and append-only output')
    prep, plan = read(PREP), read(args.plan)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Explicit root operation admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected operation field: ' + key)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Root review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
                                    review['path']: review['sha256']}, 'Exact operation source closure')
    for inventory in ('source_sha256', 'fixture_sha256'):
        for path, digest in plan[inventory].items():
            require(sha(path) == digest, 'Pinned operation source or fixture: ' + path)
    require(os.environ['CUDA_VISIBLE_DEVICES'] == plan['target']['UUID']
            and len(os.sched_getaffinity(0)) == 1, 'One leased reference GPU and CPU')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,))
    args.output.mkdir()
    write(args.output / 'pre-framework-startup.json', {'plan_sha256': sha(ADMITTED),
          'lease_FDs': leases, 'framework_imports': 0, 'GPU_calls': 0,
          'source_sha256': plan['source_sha256']})
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Operation110s')))
    signal.alarm(110)
    import torch
    from safetensors import safe_open
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as norms
    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
    loaded = importlib.util.spec_from_file_location('held_hot_cache', plan['candidate_source'])
    candidate = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(candidate)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == plan['torch_git'] and torch.cuda.device_count() == 1, 'Pinned Torch')
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix('GPU-').lower() == plan['target']['UUID'].removeprefix('GPU-').lower()
            and list(torch.cuda.get_device_capability()) == plan['target']['capability'], 'Actual reference UUID and architecture')
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / props.total_memory)
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
             torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    require(flags[:2] == (False, False), 'Original native determinism policy')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    native.disable_native_marlin_cpu_mirror()
    native.enable_native_marlin_cpu_input_layout_cache()
    with safe_open(plan['fixture'], framework='pt', device='cpu') as stream:
        x = stream.get_tensor('v.X').to('cuda')
    require(tuple(x.shape) == (1, 2047, 5376) and x.dtype == torch.bfloat16, 'Retained represented input')
    checkpoint = native.BASE / 'model.safetensors'
    require(native.checkpoint_stat(checkpoint) == tuple(plan['checkpoint_identity']['stat']),
            'Pinned immutable checkpoint stat')
    header = native.checkpoint_header(checkpoint)
    require(hashlib.sha256(json.dumps(header, separators=(',', ':')).encode()).hexdigest()
            == plan['checkpoint_header_parsed_sha256'], 'Pinned exact checkpoint header')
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
                spec.update(group_stems=group, group_shape=(2 * count, kk * 8),
                            output_slice=(0 if short.endswith('gate_proj') else count, n if short.endswith('gate_proj') else 2 * count))
            specs[layer, short] = spec
    reference = read(plan['retained_operation_reference'])
    expected = reference['results']['control']['hashes']
    require(reference['status'] == 'REPRESENTATIVE_BYTES_AND_NATIVE_VJP_EXACT', 'Retained original operation PASS')
    active = time.monotonic()
    remaining = min(40, int(110 - (active - began)))
    require(remaining > 0, 'Whole-worker budget remains before active screen')
    signal.alarm(remaining)

    def digest(value):
        require(bool(torch.isfinite(value).all()), 'Finite actual native output or prepared operand')
        return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    def cycle(arm, prove=False):
        require(time.monotonic() - active <= 40, 'Predeclared40s active operation budget')
        native.clear_native_marlin_caches()
        scope = (candidate.hot_layer_retention(native, norms, (4, 5), 575963136, 4, 5)
                 if arm == 'candidate' else packed_layer_retention(native, norms, True))
        seen = set()
        witnesses = {}
        torch.cuda.synchronize()
        started = time.monotonic()
        with scope as (stats, clear):
            for layer in (4, 5, 5, 4):
                for (owner, short), spec in specs.items():
                    if owner != layer:
                        continue
                    width = spec['shape'][1]
                    xx = x.repeat(1, 1, (width + 5375) // 5376)[..., :width].contiguous()
                    for tile, part in enumerate(xx.split(1024, dim=1)):
                        value = native._native_forward(part, spec)
                        if prove:
                            key = str(layer) + ':' + short + ':' + str(tile)
                            witness = {'Y': digest(value), 'prepared': [digest(t) for t in native._native_prepared(spec, part.device)]}
                            require(expected[key] == witness, 'Retained exact native Y/packed bytes: ' + key)
                            seen.add(key)
                            witnesses[key] = witness
                        del value
                    norms.clear_native_marlin_gpu_cache()
                    del xx
            clear()
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            require(time.monotonic() - active <= 40, 'Active operation lifetime remains bounded')
        require(stats['methods_restored'], 'Scope restores native methods')
        if prove:
            require(seen == set(expected), 'Every retained26 actual native output/prepared witness')
        return {'arm': arm, 'seconds': seconds, 'stats': dict(stats), 'proof_keys': len(seen), 'actual_witnesses': witnesses,
                'CPU_input_layout': native.cache_readout()}

    try:
        proof = cycle('candidate', prove=True)
        require(proof['stats']['logical_H2D_input_bytes'] == 575963136
                and proof['stats']['maximum_extra_vs_current_layer_bytes'] == 269402112,
                'Actual exact two-layer miss/residency ledger')
        intervals = [cycle(arm) for arm in ('control', 'candidate', 'candidate', 'control')]
        for row in intervals:
            s = row['stats']
            require((s['actual_preparation_misses'] == 8 and s['logical_H2D_input_bytes'] == 575963136)
                    if row['arm'] == 'candidate' else
                    (s['actual_GPU_cache_misses'] == 12 and s['logical_H2D_input_bytes'] == 845365248),
                    'Matched actual cold lifecycle preparations')
        means = {arm: sum(row['seconds'] for row in intervals if row['arm'] == arm) / 2
                 for arm in ('control', 'candidate')}
        write(args.output / 'operation.json', {'status': 'TARGETED_HOT_CACHE_BYTES_LEDGER_AND_SHORT_ABBA_ASSESSED',
              'plan_sha256': sha(ADMITTED), 'proof': proof, 'ABBA': intervals, 'mean_lifecycle_seconds': means,
              'candidate_control_ratio': means['candidate'] / means['control'],
              'slow_stop': means['candidate'] / means['control'] >= 1.2,
              'native_gI_and_higher_precision_references_reused': True, 'native_backward_executions': 0,
              'scope': 'Matched cold host-layout/two-layer lifecycle, one targeted changed-cache output regression against retained native proof. No full-SFT speed, physical-bandwidth or quality qualification.',
              'resources': {'actual_UUID': str(props.uuid), 'affinity': sorted(os.sched_getaffinity(0)),
                            'threads': 1, 'whole_worker_seconds': time.monotonic() - began,
                            'active_seconds': time.monotonic() - active,
                            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                            'peak_reserved_bytes': torch.cuda.max_memory_reserved()},
              'training_quality_qualified': False, 'automatic_promotion': False})
    finally:
        native.clear_native_marlin_caches()
        torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
        torch.backends.cuda.matmul.allow_tf32 = flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flags[3]
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flags[4]
        restored = flags == (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        require(restored and not native._GPU_CACHE and not native._CPU_INPUT_LAYOUT_CACHE, 'Flags and caches restored')
        write(args.output / 'cleanup.json', {'flags_restored': restored, 'GPU_cache_empty': True,
              'CPU_input_cache_empty': True, 'arithmetic_or_quality_failure_waiver': False})


if __name__ == '__main__':
    main()
