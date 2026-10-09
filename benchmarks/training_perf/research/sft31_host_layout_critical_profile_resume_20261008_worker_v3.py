"""Held all-six complete-update Kineto observation of the original mapped hot7 SFT."""
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
STEM = 'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-'
LABEL = 'sft31_native_CPU_layout_critical_profile_resume_20261008_v3'
spec = importlib.util.spec_from_file_location('original_mapped_hot7_profile_basis', HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-worker-v3.py')
host = importlib.util.module_from_spec(spec); spec.loader.exec_module(host)
prior, require, sha = host.prior, host.prior.require, host.prior.sha
ORIGINAL_INSTRUMENT = prior.instrument_source
ROOT = prior.ROOT
PREP, ADMITTED = HERE/(STEM+'preparation-v3.json'), HERE/(STEM+'admitted-plan-v3.json')
QUEUED_ROUTES = host.QUEUED_ROUTES[1:]
MLP_CLASS = 'RecomputedMLP'
MLP_NAMES = tuple(f'text_model.layers.{i}.mlp' for i in range(60))
ANNOTATION_SELECTOR = 'torch.nn.Linear or exact pinned RecomputedMLP or Gemma4Text in class name; exact native preparation/layout functions'
NAMESPACE_ROUTE = (
    "    namespace = {'__name__': '__main__', '__file__': str(worker)}",
    "    namespace = {'__name__': '__main__', '__file__': str(worker), '_profile_install': _profile_install, '_profile_export': _profile_export, '_profile_restore': _profile_restore, '_profile_observer_context': _profile_observer_context}",
    1,
)


def fork_source(source):
    """Keep every numerical/cache statement; extend the existing profile's scope."""
    source = ORIGINAL_INSTRUMENT(source)
    old_export = ('        if profiled:\n'
        '            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
        '            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(\n'
        '                sort_by="self_cuda_time_total", row_limit=35))\n')
    require(source.count(old_export) == 1, 'Original raw export and table seam')
    source = source.replace(old_export, '', 1)
    begin, end = '        gradient_start = time.perf_counter()\n', '        stop = energy.snapshot()\n'
    require(source.count(begin) == source.count(end) == 1, 'Complete original update endpoints')
    a, b = source.index(begin), source.index(end)+len(end)
    tail = source[a:b]
    grad_end = '        phases["gradient_validation_clip_seconds"] = time.perf_counter() - gradient_start\n'
    g = tail.index(grad_end)+len(grad_end)
    tail = tail.replace('            dist.all_reduce(norm_squared)\n',
        '            with torch.profiler.record_function("SFT31/norm_all_reduce"):\n'
        '                dist.all_reduce(norm_squared)\n')
    g = tail.index(grad_end)+len(grad_end)
    tail = ('        with torch.profiler.record_function("SFT31/gradient_validation_clip"):\n'
            + ''.join('    '+line if line.strip() else line for line in tail[:g].splitlines(True)) + tail[g:])
    tail = tail.replace('        if world > 1:\n            dist.barrier()\n            torch.cuda.synchronize()\n',
        '        with torch.profiler.record_function("SFT31/final_sync"):\n'
        '            if world > 1:\n                dist.barrier()\n                torch.cuda.synchronize()\n')
    source = source[:a]+''.join('    '+line if line.strip() else line for line in tail.splitlines(True))+source[b:]
    anchor = '                    torch.profiler.ProfilerActivity.CUDA], record_shapes=args.profile_shapes) if profiled else nullcontext()\n'
    require(source.count(anchor) == 1, 'Original profiler creation')
    source = source.replace(anchor, anchor+'        _profile_registry = _profile_install(policy, torch, arithmetic, repetition, rank) if profiled else None\n')
    source = source.replace('        with profile as prof, observation if repetition == 0 else nullcontext():\n',
        '        with _profile_observer_context(_profile_registry), profile as prof, observation if repetition == 0 else nullcontext(), torch.profiler.record_function("SFT31/complete_update") if profiled else nullcontext():\n')
    export_anchor = '        board = energy.interval(start, stop)\n'
    require(source.count(export_anchor) == 1, 'Export after original complete-update stop')
    source = source.replace(export_anchor,
        '        if profiled:\n'
        '            try:\n                _profile_export(prof, _profile_registry, args.output, rank)\n'
        '            finally:\n                _profile_restore(_profile_registry)\n'+export_anchor)
    return source


def inverse_source(source):
    inserted = ('        if profiled:\n'
        '            try:\n                _profile_export(prof, _profile_registry, args.output, rank)\n'
        '            finally:\n                _profile_restore(_profile_registry)\n')
    require(source.count(inserted) == 1, 'Exact post-update export inverse')
    source = source.replace(inserted, '')
    source = source.replace('        _profile_registry = _profile_install(policy, torch, arithmetic, repetition, rank) if profiled else None\n', '')
    source = source.replace('        with _profile_observer_context(_profile_registry), profile as prof, observation if repetition == 0 else nullcontext(), torch.profiler.record_function("SFT31/complete_update") if profiled else nullcontext():\n',
        '        with profile as prof, observation if repetition == 0 else nullcontext():\n')
    a = source.index('            with torch.profiler.record_function("SFT31/gradient_validation_clip"):\n')
    stop = '            stop = energy.snapshot()\n'; b = source.index(stop,a)+len(stop)
    tail = ''.join(line[4:] if line.strip() else line for line in source[a:b].splitlines(True))
    first = '        with torch.profiler.record_function("SFT31/gradient_validation_clip"):\n'
    gradient_end = '            phases["gradient_validation_clip_seconds"] = time.perf_counter() - gradient_start\n'
    g = tail.index(gradient_end)+len(gradient_end)
    tail = ''.join(line[4:] if line.strip() else line for line in tail[len(first):g].splitlines(True))+tail[g:]
    tail = tail.replace('            with torch.profiler.record_function("SFT31/norm_all_reduce"):\n                dist.all_reduce(norm_squared)\n',
                        '            dist.all_reduce(norm_squared)\n')
    tail = tail.replace('        with torch.profiler.record_function("SFT31/final_sync"):\n            if world > 1:\n                dist.barrier()\n                torch.cuda.synchronize()\n',
                        '        if world > 1:\n            dist.barrier()\n            torch.cuda.synchronize()\n')
    old_export = ('        if profiled:\n'
        '            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
        '            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(\n'
        '                sort_by="self_cuda_time_total", row_limit=35))\n')
    source = source[:a]+old_export+tail+source[b:]
    clear = '                    _packed_update_clear()\n'
    require(source.count(clear) == 1, 'Original packed update clear inverse')
    return source.replace(clear, '')


def install(policy, torch, arithmetic, repetition, rank):
    require(repetition == 1 and rank in range(6), 'One original measured update/all six ranks')
    registry = {'originals':[], 'module_calls':[], 'module_properties':[], 'restored':False}
    from qat_recomputed_mlp_policy_v1 import RecomputedMLP
    layers = tuple(policy.text_model.layers)
    require(len(layers) == 60 and len({id(layer.mlp) for layer in layers}) == 60
            and all(type(layer.mlp) is RecomputedMLP for layer in layers),
            'Original sixty distinct pinned RecomputedMLPs')
    modules = [(name,m) for name,m in policy.named_modules()
               if isinstance(m, torch.nn.Linear) or type(m) is RecomputedMLP or 'Gemma4Text' in type(m).__name__]
    observed = [(name,m) for name,m in modules if type(m) is RecomputedMLP]
    require(len(observed) == 60 and {name for name,_ in observed} == set(MLP_NAMES)
            and {id(m) for _,m in observed} == {id(layer.mlp) for layer in layers},
            'Exact original sixty MLP named_modules paths and identities')
    def wrap(owner, name, label, cls, static, spec_index=None):
        original = getattr(owner, name)
        def observed(*args, **kwargs):
            calls = registry['module_calls']; require(len(calls) < 16384, 'Scalar observer call bound')
            phase = arithmetic.phase; require(phase in ('forward','backward'), 'Original source phase')
            properties = dict(static)
            if spec_index is not None:
                item = args[spec_index]; properties.update(layer=item['layer'], group_n=item['group_shape'][0], group_k=item['group_shape'][1])
            ordinal = len(calls)
            scope = f'SFT31/critical/rank{rank}/update1/{phase}/call{ordinal}/{label}/{cls}'
            tensors = [v for v in (*args,*kwargs.values()) if isinstance(v,torch.Tensor)]
            calls.append({'ordinal':ordinal,'label':scope,'module_name':label,'module_class':cls,'properties':properties,
                'rank':rank,'repetition':1,'source_phase':phase,'grad_enabled':torch.is_grad_enabled(),
                'input_metadata':[{'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype),'device':str(v.device)} for v in tensors]})
            with torch.profiler.record_function(scope): return original(*args,**kwargs)
        registry['originals'].append((owner,name,original)); setattr(owner,name,observed)
    for name,m in modules:
        static = {k:getattr(m,k) for k in ('hidden_size','intermediate_size','eps') if isinstance(getattr(m,k,None),(int,float,bool))}
        registry['module_properties'].append({'module_name':name,'module_class':type(m).__name__,'properties':static})
        wrap(m,'forward',name,type(m).__name__,static)
    import qat_actor_native_marlin_linear_v4 as native
    for name, index in (('_cpu_input_layout',0),('_native_prepared',0),('_native_forward',1)):
        wrap(native,name,name,'native.'+name,{},index)
    return registry


def restore(registry):
    if registry is None or registry['restored']: return
    for owner,name,original in reversed(registry['originals']): setattr(owner,name,original)
    require(all(getattr(owner,name) == original for owner,name,original in registry['originals']), 'All actual observer methods restored')
    registry['restored'] = True


@contextmanager
def observer_context(registry):
    try:
        yield
    finally:
        restore(registry)


def export(prof, registry, output, rank):
    began = time.monotonic()
    restore(registry)
    trace = output/f'rank{rank}.trace.json'
    require(not trace.exists(), 'Append-only original trace')
    prof.export_chrome_trace(str(trace))
    require(trace.stat().st_size <= 512*2**20, 'Complete raw trace per-rank bound; oversize fails')
    payload = {'schema':'sft31_complete_update_scalar_sources_v1','rank':rank,'pid':os.getpid(),
        'module_calls':registry['module_calls'],'module_properties':registry['module_properties'],
        'annotation_selector':ANNOTATION_SELECTOR,'tensor_values_captured':0,'tensor_references_retained':0,
        'original_methods_restored':True,'profile_update':1,'record_shapes':False,'with_stack':False,
        'profile_memory':False,'FunctionEvent_decoding':False,'key_averages_table':False,
        'trace_bytes':trace.stat().st_size,'trace_write_seconds':time.monotonic()-began,
        'executed_source_fork_sha256':hashlib.sha256(fork_source(Path(prior.read(ADMITTED)['selected_worker_snapshot']).read_text()).encode()).hexdigest()}
    raw = json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n'
    require(len(raw.encode()) <= 8*2**20, 'Bounded scalar-only companion')
    with (output/f'rank{rank}.critical-modules.json').open('x') as stream:stream.write(raw)


def queued_leases(output, plan, plan_path, entry_path, mode):
    require(mode == 'retain' and plan['profile_policy']['complete_update'] is True, 'Only current mapped diagnostic')
    text = inspect.getsource(host.queued_leases)
    old = "    label = 'sft31_native_CPU_layout_hot7_' + mode + '_resume_20261008_v3'"
    require(text.count(old) == 1, 'Exact original label seam')
    scope = {**vars(host),'QUEUED_ROUTES':QUEUED_ROUTES}
    exec(compile(text.replace(old,'    label = '+repr(LABEL)),__file__+':queued_leases','exec'),scope)
    return scope['queued_leases'](output,plan,plan_path,entry_path,mode)


def prepared():
    require(sha(host.SOURCE) == host.SOURCE_SHA and sha(host.LEASE_SOURCE) == host.LEASE_SHA, 'Frozen original worker/lease helper')
    prior.PREP, prior.ADMITTED, prior.__file__ = PREP, ADMITTED, str(Path(__file__).resolve())
    prior.queued_leases, prior.hot7_context = queued_leases, host.hot7_context
    prior.require_hot_operation, prior.require_layout_data_gate = host.require_hot_operation, host.require_layout_data_gate
    prior.layout_validation_closure = host.layout_validation_closure
    prior.admission = host.routed(host.ORIGINAL_ADMISSION,host.ADMISSION_ROUTES,vars(prior))[0]
    prior.ORIGINAL_WORKER_SHA, prior.LEASE_HELPER_SHA = host.SOURCE_SHA, host.LEASE_SHA
    routes = tuple((a,b.replace('Bounded700s','Bounded540s'),n) for a,b,n in host.MAIN_ROUTES) + (NAMESPACE_ROUTE,)
    prior.main = host.routed(host.ORIGINAL_MAIN,routes,vars(prior))[0]
    prior.instrument_source = fork_source
    prior.main.__globals__.update(_profile_install=install,_profile_export=export,_profile_restore=restore,
                                 _profile_observer_context=observer_context)
    # This cap bounds actual native trace writes; any partial/oversize trace is a failure.
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*2**20,512*2**20))
    return prior


if __name__ == '__main__':
    if '--run' not in os.sys.argv:
        print('{"status":"DEFAULT_OFF","GPU_framework_calls":0}')
    else:
        prepared().main()
