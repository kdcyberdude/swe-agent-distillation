"""Bounded stdlib source/lifecycle proof, without Torch or tensor payloads."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, instrument_source, require, read, sha, write


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [47] and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'Owned CPU47/no GPU environment')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    selected = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_six_varying_quality_cached_v1_r6'
    job = read(selected / 'job.json')
    checks = []
    def check(ok, name):
        require(ok, name)
        checks.append(name)
    native_path = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    norm_path = ROOT / 'grpo_workstation_lab/adapters/qat_actor_eager_native_norm_forward_v2.py'
    worker_path = ROOT / 'benchmarks/training_perf/sft.py'
    snapshot = HERE / 'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py'
    check(all(sha(p) == job['source_sha256'][str(p)] == sha(selected / 'sources' / job['source_sha256'][str(p)])
              for p in (native_path, norm_path, worker_path)), 'Exact selected current+archived native/norm/SFT sources')
    check(sha(snapshot) == sha(worker_path), 'Exact selected frozen worker snapshot')
    source = snapshot.read_text()
    altered = ast.parse(instrument_source(source))
    class StripClear(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == '_packed_update_clear':
                return None
            return self.generic_visit(node)
    check(ast.dump(StripClear().visit(altered)) == ast.dump(ast.parse(source)), 'Entire selected worker AST exact after removing sole post-backward cache clear')
    check(instrument_source(source).index('loss.backward()\n                    _packed_update_clear()') >= 0,
          'Clear follows original backward and precedes original synchronization/validation/optimizer')
    parsed = ast.parse(native_path.read_text())
    chosen = ('require', 'clear_native_marlin_gpu_cache', '_current_layer', '_cache_current_layer', 'cache_readout')
    scope = {'_CPU_CACHE': {}, '_GPU_CACHE': {}, '_CPU_INPUT_LAYOUT_CACHE': {},
             '_CPU_INPUT_LAYOUT_LAYER': None, '_CPU_PREPARED_MIRROR_ENABLED': False,
             '_CPU_INPUT_LAYOUT_CACHE_ENABLED': True, '_NO_CPU_MIRROR_DEVICE': 0,
             'CPU_LIMIT_BYTES': 306561024, 'GPU_LAYER_LIMIT_BYTES': 306561024,
             '_METRICS': {key: 0 for key in ('CPU_prepared_bytes', 'GPU_current_layer_bytes', 'CPU_layer_evictions',
                                          'GPU_layer_transitions', 'GPU_peak_layer_bytes')}}
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name in chosen:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(native_path), 'exec'), scope)
    native = SimpleNamespace(**scope)
    class Tensor:
        def __init__(self, size):
            self.size, self._version = size, 0
            self.shape, self.dtype = (size,), 'opaque_fixed_bytes'
        def numel(self): return self.size
        def element_size(self): return 1
        def stride(self): return (1,)
        def storage_offset(self): return 0
    def prepared(spec, device):
        key = (spec['path'], spec['group_stems'], spec['group_shape'])
        cache = native._current_layer(device.index, spec['layer'])
        if key in cache['items']:
            return cache['items'][key]
        size = spec['group_shape'][0] * spec['group_shape'][1] * 9 // 16
        return native._cache_current_layer(device.index, spec['layer'], key, (Tensor(size - 1), Tensor(1)))
    native._native_prepared = prepared
    original = (native.clear_native_marlin_gpu_cache, native._native_prepared, native.cache_readout)
    norms = SimpleNamespace(clear_native_marlin_gpu_cache=original[0])
    spec = {'path': '/fixed/checkpoint', 'group_stems': ('q','k','k'), 'group_shape': (64,64), 'layer': 4}
    device = SimpleNamespace(index=0)
    counts = {}
    for arm in (False, True):
        native.clear_native_marlin_gpu_cache()
        with packed_layer_retention(native, norms, arm) as (stats, clear):
            first = native._native_prepared(spec, device)
            norms.clear_native_marlin_gpu_cache()
            second = native._native_prepared(spec, device)
            check((first is second) == arm, 'Actual selected cache functions: retained alias iff retention enabled '+str(arm))
            check(stats['actual_GPU_cache_misses'] == (1 if arm else 2)
                  and stats['actual_GPU_cache_hits'] == (1 if arm else 0), 'Actual hit/miss accounting '+str(arm))
            next_spec = dict(spec, layer=5)
            native._native_prepared(next_spec, device)
            check(set(native._GPU_CACHE) == {0} and native._GPU_CACHE[0]['layer'] == 5
                  and len(native._GPU_CACHE[0]['items']) == 1, 'Original preceding-layer eviction '+str(arm))
            check(native.cache_readout()['packed_retention']['logical_H2D_input_bytes']
                  == (2 if arm else 3) * 64 * 64 * 9 // 16, 'Logical input bytes, not PCIe wire counters '+str(arm))
            clear()
            check(not native._GPU_CACHE and stats['explicit_update_clears'] == 1, 'No packed state crosses update '+str(arm))
            counts[str(arm)] = dict(stats)
        check(stats['methods_restored'] and norms.clear_native_marlin_gpu_cache is original[0]
              and native._native_prepared is original[1] and native.cache_readout is original[2], 'Finally restores exact function identities '+str(arm))
    try:
        with packed_layer_retention(native, norms, True):
            result = native._native_prepared(spec, device)
            result[0]._version += 1
            native._native_prepared(spec, device)
    except RuntimeError:
        check(norms.clear_native_marlin_gpu_cache is original[0] and not native._GPU_CACHE,
              'Mutation on cached operand rejects and finally restores')
    else:
        raise AssertionError('Modified cached tensor accepted')
    try:
        with packed_layer_retention(native, norms, True):
            raise RuntimeError('intentional scope failure')
    except RuntimeError:
        check(native._native_prepared is original[1] and native.cache_readout is original[2]
              and norms.clear_native_marlin_gpu_cache is original[0] and not native._GPU_CACHE,
              'Exceptional scope strictly restores all aliases')
    headroom = []
    for rank in range(6):
        rows = read(selected / 'worker' / ('rank'+str(rank)+'.json'))['rows']
        peak = max(row['peak_reserved_bytes'] for row in rows)
        cap = job['max_gpu_memory_mib'][str(rank)] * 2**20
        check(peak + 306561024 < cap - 1024 * 2**20, 'Historical all-rank allocator headroom with1GiB runtime reserve: rank'+str(rank))
        headroom.append({'rank': rank, 'selected_peak_reserved_bytes': peak, 'queue_cap_bytes': cap,
                         'added_live_cache_bound_bytes': 306561024, 'allocator_cap_bytes': cap - 1024*2**20,
                         'historical_margin_after_added_cache_bytes': cap - 1024*2**20 - peak - 306561024})
    for name in ('sft31_packed_gpu_retention_resume_20261008.py', 'sft31_packed_gpu_retention_sft_resume_20261008.py',
                 'sft31_packed_gpu_retention_operation_resume_20261008.py'):
        ast.parse((HERE / name).read_text())
        check(True, 'Source AST parses '+name)
    paths = [native_path, norm_path, worker_path, snapshot, Path(__file__),
             HERE/'sft31_packed_gpu_retention_resume_20261008.py', HERE/'sft31_packed_gpu_retention_sft_resume_20261008.py',
             HERE/'sft31_packed_gpu_retention_operation_resume_20261008.py', selected/'job.json']
    proof = {'status': 'EXACT_SELECTED_SOURCE_AND_SCOPED_CACHE_LIFECYCLE_CPU_PROVED', 'checks': checks,
             'historical_all_rank_allocator_headroom': headroom, 'tiny_lifecycle_counts': counts,
             'source_sha256': {str(p): sha(p) for p in paths},
             'resources': {'CPU': 47, 'threads': 1, 'seconds': time.monotonic()-began,
                           'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                           'framework_imports': 0, 'GPU_calls': 0},
             'limitations': ['Historical headroom is not an actual new memory result; queue and allocator caps are mandatory.',
                            'Stub tensors exercise exact selected cache eviction functions; representative CUDA bytes/native VJP remain pending.',
                            'Default native SDPA is inherently nonrepeatable; differing end states do not prove cache arithmetic changed and do not authorize quality reuse.',
                            'Old4e70/mirror profile and two-layer rejectedGPUlayout host gaps are motivation only; selected whole-update causal waits remain unmeasured.']}
    path = HERE / 'sft31-packed-gpu-retention-resume-20261008-CPU-proof-v2.json'
    write(path, proof)
    print(json.dumps({'status': proof['status'], 'checks': len(checks), 'resources': proof['resources'], 'proof': str(path)}))


if __name__ == '__main__':
    main()
