"""Default-off launch geometry screen; original fused kernel arithmetic."""
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-tuning-'
GEOMETRIES = (('control64x64w8', 64, 64, 8), ('tile32x32w4', 32, 32, 4), ('tile32x64w4', 32, 64, 4))


def load(name):
    path = HERE / ('baseline32k-large-attention-fused-op-' + name + '.py')
    spec = importlib.util.spec_from_file_location('frozen_tuning_' + name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


old = load('contraction-v1')
POLICY = old.POLICY
LIMITS = dict(old.LIMITS, worker_seconds=70, queue_seconds=90,
    decision='Screen launch-only geometry against original fused control on both actual cases; stop clearly slower variants.')
KERNEL_SHA = hashlib.sha256(old.candidate().KERNEL_SOURCE.encode()).hexdigest()


def contraction(torch, kernel, geometry):
    if geometry not in GEOMETRIES:
        raise ValueError('Exact three protected launch geometries')
    impl = old.candidate()
    source = inspect.getsource(impl.contraction)
    _, bm, bn, warps = geometry
    before = 'kernel[((nkeys + 63) // 64, 8)]'
    after = f'kernel[((nkeys + {bm - 1}) // {bm}, {512 // bn})]'
    meta_before = 'BM=64, BN=64, BK=32, num_warps=8,'
    meta_after = f'BM={bm}, BN={bn}, BK=32, num_warps={warps},'
    changed = source
    for first, second in ((before, after), (meta_before, meta_after)):
        if changed.count(first) != 1:
            raise ValueError('One exact grid/launch seam')
        changed = changed.replace(first, second, 1)
    inverse = changed
    for first, second in reversed(((before, after), (meta_before, meta_after))):
        if inverse.count(second) != 1:
            raise ValueError('One exact inverse launch seam')
        inverse = inverse.replace(second, first, 1)
    if inverse != source:
        raise ValueError('Original complete contraction inverse')
    scope = dict(impl.contraction.__globals__)
    exec(compile(changed, __file__ + ':' + geometry[0], 'exec'), scope)
    return scope['contraction'](torch, kernel)


class RetainedLaunch:
    def __init__(self, kernel):
        self.kernel, self.last = kernel, None

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        def invoke(*args, **kwargs):
            self.last = launch(*args, **kwargs)
            return self.last
        return invoke


def resources(compiled, geometry):
    cache = Path(os.environ['TRITON_CACHE_DIR']).resolve()
    artifacts = []
    for name, value in compiled.metadata_group.items():
        path = Path(value).resolve()
        if path.suffix not in ('.json', '.ptx', '.cubin'):
            continue
        if not path.is_relative_to(cache) or path.is_symlink() or path.stat().st_size > 4 * 2**20:
            raise ValueError('Only bounded job-owned compiled artifacts')
        data = path.read_bytes()
        artifacts.append(dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return dict(geometry=list(geometry), kernel_source_sha256=KERNEL_SHA, compiled_hash=compiled.hash,
        loaded_registers_per_thread=compiled.n_regs, loaded_local_size_words=compiled.n_spills,
        dynamic_shared_bytes=compiled.metadata.shared, num_warps=compiled.metadata.num_warps,
        num_ctas=compiled.metadata.num_ctas, artifacts=artifacts,
        measured_occupancy=None, measured_spill_traffic=None, executed_tensor_instructions=None,
        scope='CUDA loaded function attributes and retained artifacts; n_spills is LOCAL_SIZE_BYTES/4, not measured spill traffic.')


def run(torch, dh, dl, ph, pl, q, g, *, fixture_record, enabled=False, counter_evidence=None):
    if enabled is not True or fixture_record.get('label') not in ('full256', 'tail'):
        raise RuntimeError('Explicit root admission and unchanged real fixtures required')
    impl = old.candidate()
    if hashlib.sha256(impl.KERNEL_SOURCE.encode()).hexdigest() != KERNEL_SHA:
        raise ValueError('Original immutable kernel source')
    kernel = impl.bind_kernel()
    proxies = {name: RetainedLaunch(kernel) for name, *_ in GEOMETRIES}
    functions = {row[0]: contraction(torch, proxies[row[0]], row) for row in GEOMETRIES}
    times = {}; deadline = time.monotonic() + LIMITS['worker_seconds']
    torch.cuda.reset_peak_memory_stats(dh.device)
    def timed(name, fn):
        if time.monotonic() >= deadline:
            raise TimeoutError('Bounded launch tuning')
        torch.cuda.synchronize(dh.device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record(); start = time.perf_counter(); value = fn(); end.record(); torch.cuda.synchronize(dh.device)
        times.setdefault(name, []).append(dict(host_seconds=time.perf_counter()-start,
            CUDA_event_seconds=begin.elapsed_time(end)/1000))
        if torch.cuda.max_memory_reserved(dh.device) > LIMITS['GPU_peak_reserved_bytes']:
            raise MemoryError('Original four-GiB allocation cap')
        return value
    nk, nv, ledger = timed('native_numerical', lambda: old.native_serial(torch, dh, dl, ph, pl, q, g))
    rk, rv, ak, av = timed('FP32_reference_and_error_envelope', lambda: old.fp32_reference(torch, dh, dl, ph, pl, q, g))
    native_errors = {name: old.errors(torch, value, ref, bound, dh.shape[1])
        for name, value, ref, bound in (('dK', nk, rk, ak), ('dV', nv, rv, av))}
    variants = []
    for geometry in GEOMETRIES:
        name = geometry[0]
        ck, cv = timed(name + '_JIT_and_numerical', lambda name=name: functions[name](dh, dl, ph, pl, q, g))
        comparison = {key: dict(candidate_to_FP32=old.errors(torch, value, ref, bound, dh.shape[1]),
            native_candidate_exact_diagnostic=bool(torch.equal(native, value)))
            for key, value, native, ref, bound in (('dK', ck, nk, rk, ak), ('dV', cv, nv, rv, av))}
        passed = all(v['diagnostic_screen_pass'] for v in native_errors.values()) and all(
            v['candidate_to_FP32']['diagnostic_screen_pass'] for v in comparison.values())
        variants.append(dict(name=name, geometry=list(geometry), comparisons=comparison,
            diagnostic_screen_pass=passed, compiled_resources=resources(proxies[name].last, geometry),
            status='numerical_screen_pass' if passed else 'diagnostic_failed'))
        del ck, cv
    del nk, nv, rk, rv, ak, av
    control = variants[0]
    for variant in variants[1:]:
        if not (control['diagnostic_screen_pass'] and variant['diagnostic_screen_pass']):
            continue
        name = variant['name']; paired = []
        for repeat in range(LIMITS['timed_repeats']):
            order = ('control64x64w8', name) if repeat % 2 == 0 else (name, 'control64x64w8')
            observations = {}
            for launch_name in order:
                value = timed(name + '_pair_' + launch_name, lambda launch_name=launch_name: functions[launch_name](dh, dl, ph, pl, q, g))
                del value
                observations[launch_name] = times[name + '_pair_' + launch_name][-1]
            a, b = observations['control64x64w8'], observations[name]
            paired.append(dict(order=list(order), control=a, variant=b))
            if b['host_seconds'] > 1.25*a['host_seconds'] and b['CUDA_event_seconds'] > 1.25*a['CUDA_event_seconds']:
                variant['status'] = 'stop_clearly_slower'; break
            variant['status'] = 'provisional_launch_screen_pass'
        variant.update(paired_times=paired,
            control_over_variant_host=statistics.median(p['control']['host_seconds'] for p in paired)/statistics.median(p['variant']['host_seconds'] for p in paired),
            control_over_variant_CUDA=statistics.median(p['control']['CUDA_event_seconds'] for p in paired)/statistics.median(p['variant']['CUDA_event_seconds'] for p in paired))
    return dict(schema='baseline32k_fused_launch_tuning_result_v1',
        status='provisional_contraction_screen_pass' if all(v['diagnostic_screen_pass'] for v in variants) else 'diagnostic_failed',
        fixture_record=fixture_record, policy=POLICY, limits=LIMITS, variants=variants,
        native_to_FP32=native_errors, native_actual_ledger=ledger, phase_times=times,
        FP32_reference_reuse='Original unchanged oracle/envelope calculated once for this case, shared by every launch; prior scalar result is pinned, no reference tensor payload was retained.',
        peak_reserved_bytes=torch.cuda.max_memory_reserved(dh.device), numerical_qualified=False,
        pilot_quality_qualified=False, broader_quality_qualified=False, useful_MFU=None,
        scope='Launch-only native global dK/dV contraction; no whole-attention, training-quality or600 claim.')


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"fixture_payload_reads":0}')
