"""Held current-source two-layer CUDA loader/owner gate; original numerical bounds."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'sft31-ignored-frozen-two-layer-resume-20261009-'
PREP = HERE / (STEM + 'preparation-v2.json')
AP = HERE / (STEM + 'admitted-plan-v2.json')
ORIGINAL = HERE / 'sft31_layer_owner_checkpoint_probe_v1.py'
ORIGINAL_SHA = '5e8bb80f3a6cbfa86b3dbd49f1e73bc98caad1be5137245f229ac334fc8cf81a'


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


NATIVE_OLD = 'NATIVE = HERE / "sft31-layer-backward-native-v1.draft.py"'
NATIVE_NEW = 'NATIVE = ADAPTERS / "qat_actor_native_marlin_linear_v4.py"'
LOAD_OLD = '        exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)'
LOAD_NEW = '        exec(compile(_current_native_source(path), str(path), "exec"), module.__dict__)'
DECODE_OLD = '''                packed = {key: checkpoint.get_tensor(stem + "." + key)
                          for key in ("weight_packed", "weight_scale", "weight_shape")}
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
                del packed'''
DECODE_NEW = '''                if mode == "candidate":
                    loaded[name] = _row_first_quantized(checkpoint, stem, target, scheme)
                    loaded[name].requires_grad_(target.requires_grad)
                    continue
                packed = {key: checkpoint.get_tensor(stem + "." + key)
                          for key in ("weight_packed", "weight_scale", "weight_shape")}
                value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
                del packed'''
STATE_OLD = '    return policy.train(), owner'
STATE_NEW = '    policy._current_loader_proof = _loader_proof(policy, mode, mesh)\n    return policy.train(), owner'
RESULT_OLD = '            "executed_native_draft_sha256": sha(NATIVE),'
RESULT_NEW = '''            "executed_native_base_sha256": sha(NATIVE),
            "executed_native_bridge_sha256": hashlib.sha256(_current_native_source(NATIVE).encode()).hexdigest(),
            "loader_proof": policy._current_loader_proof,'''
COMPARE_OLD = '''            for case in range(2):
                require(a["cases"][case]["initial_adapter_sha256"] == b["cases"][case]["initial_adapter_sha256"], "Common adapter state changed")'''
COMPARE_NEW = '''            require(a["loader_proof"]["projections"] == b["loader_proof"]["projections"], "Original/candidate GPU local frozen BF16 bytes/state differ")
            require(a["loader_proof"]["managed_frozen_projection_count"] == 13 and b["loader_proof"]["managed_frozen_projection_count"] == 0,
                "Original dense FSDP versus ignored-frozen ownership role differs")
            require(sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) <= 1024**3, "Component disk1GiB cap")
            for case in range(2):
                require(a["cases"][case]["initial_adapter_sha256"] == b["cases"][case]["initial_adapter_sha256"], "Common adapter state changed")'''
CAP_OLD = '    import torch\n    import torch.distributed as dist\n    from torch.distributed import init_device_mesh'
CAP_NEW = '    _startup_envelope(output, rank, "pre_framework")\n' + CAP_OLD
CUDA_OLD = '    torch.cuda.set_device(rank)'
CUDA_NEW = '    _startup_envelope(output, rank, "pre_cuda")\n' + CUDA_OLD + '\n    _startup_envelope(output, rank, "post_cuda")'
NCCL_OLD = '    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=torch.device("cuda", rank))'
NCCL_NEW = '''    _startup_envelope(output, rank, "pre_nccl")
    try:
        dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=torch.device("cuda", rank))
    except BaseException as error:
        _startup_envelope(output, rank, "nccl_error", error)
        raise
    _startup_envelope(output, rank, "post_nccl")'''


def instrument(source):
    require(hashlib.sha256(source.encode()).hexdigest() == ORIGINAL_SHA, 'Exact original executed component harness')
    pairs = [(NATIVE_OLD, NATIVE_NEW), (LOAD_OLD, LOAD_NEW), (DECODE_OLD, DECODE_NEW),
             (STATE_OLD, STATE_NEW), (RESULT_OLD, RESULT_NEW), (COMPARE_OLD, COMPARE_NEW), (CAP_OLD, CAP_NEW), (CUDA_OLD, CUDA_NEW), (NCCL_OLD, NCCL_NEW)]
    changed = source
    for before, after in pairs:
        require(changed.count(before) == 1, 'Unique component source seam')
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(pairs):
        require(restored.count(after) == 1, 'Unique component inverse')
        restored = restored.replace(after, before, 1)
    require(restored == source, 'Original fixtures/math/thresholds/lifetime/resources source inverse')
    ast.parse(changed)
    return changed



def _startup_envelope(output, rank, phase, error=None):
    import time
    status = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmSize:', 'VmPeak:', 'VmRSS:', 'VmHWM:')):
            key, value = line.split(':', 1); status[key + '_bytes'] = int(value.split()[0]) * 1024
    record = {'rank': rank, 'phase': phase, 'pid': os.getpid(), 'monotonic_seconds': time.monotonic(),
              'RLIMIT_AS_bytes': list(resource.getrlimit(resource.RLIMIT_AS)),
              'RLIMIT_RSS_bytes': list(resource.getrlimit(resource.RLIMIT_RSS)), **status}
    if error is not None: record['exception'] = {'type': type(error).__name__, 'message': str(error)[:1024]}
    with (output / f'rank{rank}.startup-{phase}.json').open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False); f.write('\n')


def _current_native_source(path):
    import sft31_ignored_frozen_source_facade_resume_20261009_v2 as bridge
    require(Path(path).resolve() == bridge.NATIVE, 'Exact current native path')
    return bridge.native_source(Path(path).read_text())


def _loader_proof(policy, mode, mesh):
    import torch
    from torch.distributed.tensor import DTensor, Shard
    selected = [m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]
    require(len(selected) == 13 and mesh.device_type == 'cuda' and mesh.size() == 6, 'Actual two-layer CUDA mesh')
    managed = set()
    for fsdp_module in [*policy.text_model.layers, policy]:
        for group in fsdp_module._get_fsdp_state()._fsdp_param_groups:
            managed.update((id(p._module_info.module), p._module_info.param_name) for p in group.fsdp_params)
    projections = {}
    for m in selected:
        w = m.weight
        require(isinstance(w, DTensor) and w.placements == (Shard(0),) and w.device_mesh is mesh
                and not w.requires_grad and w.dtype == torch.bfloat16, 'Original global parameter ownership/state')
        local = w.to_local().detach()
        n, k = w.shape; rank = mesh.get_local_rank(); chunk = (n + 5) // 6
        rows = min(chunk, max(0, n - rank * chunk))
        require(local.shape == (rows, k) and w.stride() == (k, 1)
                and local.device == torch.device('cuda', torch.cuda.current_device())
                and local.is_contiguous() and torch.isfinite(local).all(), 'Actual CUDA local transfer, stride and finite state')
        raw = local.cpu().contiguous().view(torch.uint8).numpy()
        projections[m._actor_native_marlin_spec['stem']] = {'shape': [n, k], 'stride': [k, 1],
            'local_shape': list(local.shape), 'local_stride': list(local.stride()),
            'dtype': str(w.dtype), 'device': str(local.device), 'requires_grad': False,
            'placements': ['Shard(0)'], 'local_BF16_sha256': hashlib.sha256(memoryview(raw)).hexdigest()}
        del raw, local
    count = sum((id(m), 'weight') in managed for m in selected)
    require(count == (13 if mode == 'control' else 0), 'Actual FSDP frozen projection ownership')
    return {'projections': projections, 'managed_frozen_projection_count': count,
            'scope': 'Only actual layers4/5,13 projections; no fullmodel/head/state qualification'}


def namespace():
    from sft31_row_first_loader_facade_resume_20261009_v1 import row_first_quantized
    tree = ast.parse(instrument(ORIGINAL.read_text()))
    require(isinstance(tree.body[-1], ast.If), 'Original main entry seam')
    tree.body.pop()
    ns = {'__file__': str(Path(__file__).resolve()), '__name__': 'held_current_component',
          '_current_native_source': _current_native_source, '_row_first_quantized': row_first_quantized,
          '_loader_proof': _loader_proof, '_startup_envelope': _startup_envelope, 'resource': resource}
    exec(compile(tree, str(Path(__file__).resolve()) + ':original_component', 'exec'), ns)
    ns['PLAN'] = AP
    return ns


def admission():
    prep = json.loads(PREP.read_text()); plan = json.loads(AP.read_text())
    require(set(plan) == set(prep) | {'root_source_admission'} and prep['default_off'] is True
            and prep['dispatch_allowed'] is False and plan['default_off'] is False
            and plan['dispatch_allowed'] is True, 'Explicit root current component admission')
    require(all(plan[k] == v for k, v in prep.items() if k not in ('source_sha256', 'default_off', 'dispatch_allowed')),
            'Protected original numerical fixtures and resource bounds')
    review = plan['root_source_admission']
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP), review['path']: review['sha256']},
            'Exact root source closure')
    for path, digest in plan['source_sha256'].items(): require(sha(path) == digest, 'Pinned source/evidence changed')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', action='store_true'); p.add_argument('--plan', type=Path)
    p.add_argument('--_rank', choices=('control', 'candidate')); p.add_argument('--output', type=Path); a = p.parse_args()
    if not a.run and not a._rank:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}'); return
    require(a.output and (a._rank or a.plan == AP), 'Exact root plan/output route')
    admission(); ns = namespace()
    if a._rank: ns['rank_run'](a._rank, a.output)
    else: ns['controller'](a.output)


if __name__ == '__main__': main()
