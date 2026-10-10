"""Default-off continuous composition; exact frozen arithmetic and TP loop."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import linecache
import os
from pathlib import Path
import sys
from types import FunctionType, ModuleType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
TP = 'sft31-current-ten-minute-sustained-resume-20261010-'
CB = 'sft31-current-P2P-fused-pack-combined-resume-20261010-'
GF = 'sft31-current-attention-fused-pack-training-resume-20261010-'
P2 = 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-'
ENTRY = Path(__file__).resolve()
PREPS = {mode: HERE / (PREFIX + f'prepare-{mode}-v1.json') for mode in ('integration', 'sustained')}
APS = {mode: HERE / (PREFIX + f'admitted-{mode}-v1.json') for mode in PREPS}
PREP = AP = None
CAP = 3346366464
sys.path.insert(0, str(HERE))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


tp = load(HERE / (TP + 'worker-v3.py'), 'private_frozen_continuous_loop')
require, read, sha, write, seams = tp.require, tp.read, tp.sha, tp.write, tp.seams
cohort_source, pristine = tp.cohort_source, tp.pristine
BINDING1, BINDING2, MLP_INSTALLER = tp.BINDING1, tp.BINDING2, tp.MLP_INSTALLER
INSTALLER = HERE / (GF + 'installer-v1.py')
CENTERED = HERE / 'sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py'
BINDING, OWNER = HERE / (P2 + 'binding-v1.py'), HERE / (P2 + 'candidate-v1.py')
EARNED_FIELD_CHANGES = tp.EARNED_FIELD_CHANGES | frozenset(('centered_attention', 'attention_prerequisites',
    'fused_attention', 'fused_attention_prerequisites', 'raw_resident', 'two_buffer_prefetch',
    'prefetch_prerequisites', 'combined_prerequisites', 'combined_actual_prerequisites'))
QUALITY_DECLARATION = 'New original-six-batch continuous P2P/fused-pack cohort requires actual Adam6 source/runtime/fit/finite before600s; numerical, pilot, broader quality, controlled gain, sustained MFU, hardware and equivalent-quality qualification held.'


def counts(updates):
    require(type(updates) is int and 1 <= updates <= 512, 'Actual bounded completed updates')
    passes = updates + 1
    return dict(passes=passes, phase_entries=2 * passes, outer_entries=120 * passes,
        private_VJPs=700 * passes, raw_gathers=119 + 118 * updates,
        async_gathers=59 * passes, synchronous_gathers=60 + 59 * updates,
        manual_regions=180 * passes, forward_mm=10080 * passes, backward_mm=22080 * passes,
        FP32_output_mm=32160 * passes, BF16_input_mm=32160 * passes,
        analytic_one_key_rows=1920 * passes, KV_group_adds=4320 * passes,
        outer_KV_adds=3360 * passes, forward_pack_calls=3360 * passes,
        backward_pack_calls=3360 * passes, fused_launches=1680 * passes)


def compile_module(source, path, name, namespace=None):
    module = ModuleType(name)
    module.__dict__.update(__file__=str(path), **(namespace or {}))
    filename = str(path) + ':private_combined_continuous'
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, 'exec'), vars(module))
    return module


class Runtime(tp.Runtime):
    def report(self):
        result = super().report()
        result['combined_counts'] = counts(self.completed_updates)
        return result


def build_attention_installer(runtime):
    original = CENTERED.read_text()
    # All changes are whole-source checked inverses; kernel/core sources remain frozen.
    old_marker = '''        require(self.step == 0 and self.active is None and repetition == 1 and batch_index == 0
                and targets == 417 and len(batch_sha) == len(initial_sha) == 64,
                "Original genuine Adam1/batch0 after warmup/reset")
        require(self.calls[0] == {"forward":{"local":100,"global":20},
                                  "backward":{"local":50,"global":10}}, "Full original warmup and outer replay")
        self.step, self.batch = 1, (batch_sha,initial_sha,targets)'''
    new_marker = '''        require(not self.closed and self.active is None and repetition == self.step + 1
                and 1 <= repetition <= 512, "Continuous monotonic original Adam marker")
        require(self.calls[self.step] == {"forward":{"local":100,"global":20},
                                  "backward":{"local":50,"global":10}}, "Complete preceding warm/productive pass")
        _sustained_runtime.marker(repetition, batch_index, batch_sha, initial_sha, targets)
        self.step, self.batch = repetition, (batch_sha,initial_sha,targets)
        self.calls[repetition] = {phase: {kind: 0 for kind in ("local", "global")}
                                for phase in ("forward", "backward")}'''
    old_close = '''                require(self.step == 1 and self.calls == {0:expected,1:expected} and self.restored == 360
                        and not self.secondary_errors and flags(self.torch) == [False]*5,
                        "New manual warm+Adam1:240FW/120VJP/360regions, not old nested SDPA counts")
                require(self.core.ledger == dict(forward_mm=20160,backward_mm=44160,FP32_output_mm=64320,
                    BF16_input_mm=64320,analytic_one_key_rows=3840,KV_group_adds=8640,outer_KV_adds=6720),
                    "Original50local/10global warm/replay/update1 manual ledger")'''
    new_close = '''                n = _sustained_runtime.completed_updates
                expected_counts = _combined_counts(n)
                require(self.step == n and self.calls == {step:expected for step in range(n + 1)}
                        and self.restored == expected_counts["manual_regions"]
                        and not self.secondary_errors and flags(self.torch) == [False]*5,
                        "Every original warm/productive manual pass and restoration")
                require(self.core.ledger == {key: expected_counts[key] for key in
                    ("forward_mm", "backward_mm", "FP32_output_mm", "BF16_input_mm",
                     "analytic_one_key_rows", "KV_group_adds", "outer_KV_adds")},
                    "Actual original50local/10global continuous manual ledger")'''
    centered_source = seams.change(original, ((old_marker, new_marker), (old_close, new_close),
        ('for step in (0,1)}', 'for step in (0,)}')))
    centered = compile_module(centered_source, CENTERED, 'private_continuous_centered_owner',
        {'_sustained_runtime': runtime, '_combined_counts': counts})
    fused_source = INSTALLER.read_text()
    start = fused_source.index('    def finish(self, completed):')
    end = fused_source.index('\n\nbaseline.Owner = Owner', start)
    old_finish = fused_source[start:end]
    new_finish = '''    def finish(self, completed):
        primary = None
        try:
            record = super().finish(completed)
        except BaseException as error:
            primary = error
            record = getattr(self, "cleanup_record", None)
            if record is None:
                record = dict(rank=self.rank, mode=self.mode, completed=False,
                    cleanup_errors=[dict(stage="manual_close", type=type(error).__name__, message=str(error))])
                self.cleanup_record = record
        record.update(packing_ledger=dict(self.core.packing_ledger),
                      fused_ledger=dict(self.core.fused_ledger), fill_ledger=dict(self.core.fill_ledger),
                      incoming_fill=self.incoming_fill,
                      final_fill=bool(self.torch.utils.deterministic.fill_uninitialized_memory))
        try:
            fill = self.core.fill_ledger
            require(fill["entries"] == fill["restored"] and not fill["secondary_errors"]
                    and record["final_fill"] == self.incoming_fill,
                    "Partial or complete close retains every fill restoration failure")
            if completed:
                c = _combined_counts(_sustained_runtime.completed_updates)
                require(self.core.packing_ledger["forward_pack_calls"] == c["forward_pack_calls"]
                        and self.core.packing_ledger["backward_pack_calls"] == c["backward_pack_calls"]
                        and self.core.fused_ledger["launches"] == c["fused_launches"],
                        "Actual warm plus N original generic packing/fusion calls")
                require(fill == dict(entries=c["manual_regions"], completed=c["manual_regions"],
                        restored=c["manual_regions"], incoming=[self.incoming_fill] * c["manual_regions"],
                        secondary_errors=[]), "Every completed private operation restores fill")
        except BaseException as secondary:
            record["completed"] = False
            record["cleanup_errors"].append(dict(stage="generic_pack_count_contract",
                type=type(secondary).__name__, message=str(secondary)))
            if primary is None: raise
            baseline.cleanup.retain_secondaries(primary, [("generic_pack_count_contract", secondary)])
        if primary is not None: raise primary
        return record
'''
    gf_source = seams.change(fused_source, ((
        'baseline = load(HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py",\n                "private_original_centered_installer_for_fused_pack")',
        'baseline = _continuous_centered_installer'), (old_finish, new_finish)))
    return compile_module(gf_source, INSTALLER, 'private_continuous_exact_GF',
        {'_continuous_centered_installer': centered, '_sustained_runtime': runtime, '_combined_counts': counts})


def build_binding(runtime):
    baseline = compile_module(seams.binding_source(BINDING1.read_text()), BINDING1,
        'private_continuous_original_binding', {'_sustained_runtime': runtime})
    p2_source = seams.change(BINDING.read_text(), (('baseline = old.baseline', 'baseline = _continuous_baseline'),))
    binding = compile_module(p2_source, BINDING, 'private_continuous_P2_binding', {'_continuous_baseline': baseline})
    owner_source = seams.change(OWNER.read_text(), (
        ('len(self.issue_ledger) < 237, "Admitted warm/Adam1 gather bound"',
         'len(self.issue_ledger) < 119 + 118 * 512, "Admitted continuous512 gather bound"'),
        ('len(self.issue_ledger) == 237 and len(self.visits) == 240',
         'len(self.issue_ledger) == 119 + 118 * _sustained_runtime.completed_updates and len(self.visits) == 120 * (_sustained_runtime.completed_updates + 1)'),
        ('self.byte_checks_started == self.byte_checks_returned == 237',
         'self.byte_checks_started == self.byte_checks_returned == 119 + 118 * _sustained_runtime.completed_updates'),
        ('self.gather_calls_started == self.gather_calls_returned == 237',
         'self.gather_calls_started == self.gather_calls_returned == 119 + 118 * _sustained_runtime.completed_updates')))
    owner = compile_module(owner_source, OWNER, 'private_continuous_P2_owner', {'_sustained_runtime': runtime})
    actual = binding.make_scope_module.__globals__
    original_load = actual['load']
    def private_load(path, name):
        return owner if Path(path) == OWNER else original_load(path, name)
    actual['load'] = private_load
    binding.continuous_owner = owner
    return binding


def training_source(source, mode):
    cb = load(HERE / (CB + 'worker-v1.py'), 'private_exact_CB_tensor_source')
    namespace = {**vars(tp), 'pristine': cb}
    return FunctionType(tp.training_source.__code__, namespace, 'training_source')(source, mode)


def build_route(plan, output):
    cb = load(HERE / (CB + 'worker-v1.py'), 'new_private_frozen_combined_route')
    route = cb.base.worker
    route.raw_outer_source, route.route_main_source = cb.raw_outer_source, cb.route_main_source
    v4, gpu = route.worker, route.worker.base
    require(v4.BINDING == BINDING and gpu.STRICT_HELPER == INSTALLER, 'Exact combined callable selectors')
    runtime = Runtime(plan)
    old_loader = route.load
    dispatch, binding = build_attention_installer(runtime), build_binding(runtime)
    marker = '            write(output / f"inner-MLP-checkpoint-bypass-rank{rank}.json",'
    mlp_source = seams.change(MLP_INSTALLER.read_text(), ((marker,
        '            stats.update(expected_total_private_VJP_calls=700 * (_sustained_runtime.completed_updates + 1),\n                         expected_outer_layer_entries=120 * (_sustained_runtime.completed_updates + 1))\n' + marker),))
    mlp = compile_module(mlp_source, MLP_INSTALLER, 'private_continuous_MLP_restore', {'_sustained_runtime': runtime})
    def private_load(path, name):
        for expected, value in ((INSTALLER, dispatch), (BINDING, binding), (MLP_INSTALLER, mlp)):
            if Path(path) == expected: return value
        return old_loader(path, name)
    dispatch.install.__globals__['load'] = private_load
    gpu.load = v4.load = route.load = private_load
    gpu._sustained_runtime = runtime
    context = cb.base.CONTEXT_SOURCE + '\n' + inspect.getsource(gpu.strict_training_step)
    context = seams.change(context, (
        ('record["regions_restored"] == 360 and record["manual_mm_ledger"]["BF16_input_mm"] == 64320',
         'record["regions_restored"] == 180 * (_sustained_runtime.completed_updates + 1) and record["manual_mm_ledger"]["BF16_input_mm"] == 32160 * (_sustained_runtime.completed_updates + 1)'),
        ('"training_updates_expected": 1,', '"training_updates_expected": _sustained_runtime.completed_updates,'),
        ('    require(ACTIVE and len(STRICT_SCOPES) == 1 and repetition == 1 and batch_index == 0 and targets == 417,\n            "Original first productive marker after existing adapter reset/digest guard")',
         '    require(ACTIVE and len(STRICT_SCOPES) == 1, "Installed continuous combined scope")\n    _sustained_runtime.marker(repetition, batch_index, batch_sha, initial_sha, targets)'),
        ('                errors.append({"type": type(secondary).__name__, "message": str(secondary)})',
         '                if hasattr(scope, "cleanup_record"): records.append(scope.cleanup_record)\n                errors.append({"type": type(secondary).__name__, "message": str(secondary)})')))
    tp.compile_functions(context, ('raw_route_context', 'strict_training_step'), vars(gpu))
    v4.raw_route_context = route.raw_route_context = gpu.raw_route_context
    v4.strict_training_step = route.strict_training_step = gpu.strict_training_step
    original_ready = route.raw_training_ready
    def ready(policy):
        original_ready(policy)
        runtime.ready(plan['GPU_UUIDs'], int(os.environ['LOCAL_RANK']))
    route.raw_training_ready, route.training_source = ready, training_source
    original_storage = v4.layer_shard_storage_guard
    storage_ns = dict(original_storage.__globals__)
    storage_source = seams.change(inspect.getsource(original_storage), (('{"candidate": 1}', '{"candidate": 512}'),))
    tp.compile_functions(storage_source, ('layer_shard_storage_guard',), storage_ns)
    v4.layer_shard_storage_guard = route.layer_shard_storage_guard = storage_ns['layer_shard_storage_guard']
    original_outer, original_main = route.raw_outer_source, route.route_main_source
    def inject(source, marker, target):
        return seams.change(source, ((marker, marker + '\n    ' + target + '.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'),))
    def outer_source(source):
        return seams.change(inject(original_outer(source), "    globals_['_layer_shard_storage_guard']=_layer_shard_storage_guard", 'globals_'),
                            (("'ENDPOINTS':{'candidate':1}", "'ENDPOINTS':{'candidate':512}"),))
    def main_source(source):
        changed = inject(original_main(source), "    namespace['_layer_shard_storage_guard']=_layer_shard_storage_guard", 'namespace')
        changes = [('Declared240s held GPU-accum update1 rank', 'Declared bounded combined continuous rank'),
                   ('dict(mode=args.mode,endpoint_updates=n,', 'dict(mode=args.mode,endpoint_updates=_sustained_runtime.completed_updates,maximum_endpoint_updates=n,')]
        if plan['budget']['rank_seconds'] != 240: changes.append(('signal.alarm(240)', f"signal.alarm({plan['budget']['rank_seconds']})"))
        return seams.change(changed, tuple(changes))
    route.raw_outer_source, route.route_main_source = outer_source, main_source
    namespace = {**vars(route.worker.original), **vars(route), '__file__': str(ENTRY), 'AP': AP, 'PREP': PREP,
        'admission': admission, '_sustained_runtime': runtime, '_sustained_begin': runtime.begin, '_sustained_complete': runtime.complete}
    namespace['queued_leases'] = FunctionType(route.queued_leases.__code__, namespace, 'queued_leases')
    run = FunctionType(route.run.__code__, namespace, 'run')
    return NS(runtime=runtime, run=run, namespace=namespace, route=route, binding=binding,
        dispatch=dispatch, mlp=mlp, outer_source=outer_source, main_source=main_source)


def combined_admission(plan, review):
    cb = load(HERE / (CB + 'worker-v1.py'), 'untouched_actual_combined_admission')
    earned = cb.admission(cb.AP)
    for key in ('centered_attention', 'fused_attention', 'two_buffer_prefetch'):
        require(plan[key] == earned[key], 'Exact admitted combined switches: ' + key)
    for key in ('raw_resident', 'attention_prerequisites', 'fused_attention_prerequisites', 'prefetch_prerequisites', 'combined_prerequisites'):
        require(plan[key] == earned[key], 'Exact frozen combined contract: ' + key)
    refs = plan['combined_actual_prerequisites']
    require(review['combined_actual_prerequisites'] == refs, 'Review pins actual combined Adam1 evidence')
    runtime = cb.base.pinned(refs['runtime'], 'Actual combined runtime')
    finite = cb.base.pinned(refs['finite'], 'Actual combined finite')
    require(runtime['combined_source_and_runtime_closure_passed'] and runtime['runtime_metadata_closure_passed']
            and runtime['packing_fusion_fill_all6_passed'] and runtime['P2_runtime_order_all6_passed']
            and finite['tensor_integrity_passed'] and finite['actual_productive_updates'] == 1
            and all(v is False for v in runtime['qualification'].values())
            and all(v is False for v in finite['qualification'].values()), 'Combined Adam1 prerequisites preserve all qualification holds')
    for path in (ENTRY, HERE / (PREFIX + 'controller-v1.py'), INSTALLER, CENTERED,
                 HERE / (GF + 'candidate-v1.py'), BINDING, OWNER,
                 HERE / (TP + 'worker-v3.py'), HERE / (TP + 'installer-v1.py'), HERE / (TP + 'candidate-v1.py')):
        require(review['reviewed_source_sha256'][str(path)] == sha(path), 'Reviewed actual continuous provider: ' + str(path))


_admission_source = seams.change(inspect.getsource(tp.admission), (
    ("'layer_sharded_binding', 'inner_mlp_replay'}", "'layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention', 'two_buffer_prefetch'}"),
    ("for key in ('layer_sharded_binding', 'inner_mlp_replay'):", "for key in ('layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention', 'two_buffer_prefetch'):"),
    ('dict(rank_seconds=1140, child_seconds=1170, controller_seconds=1190, queue_seconds=1200)',
     'dict(rank_seconds=940, child_seconds=970, controller_seconds=990, queue_seconds=1000)'),
    ('    return plan', '    combined_admission(plan, review)\n    return plan')))
exec(compile(_admission_source, str(ENTRY) + ':checked_continuous_admission', 'exec'), globals())


def run(mode, output):
    require(mode == 'candidate', 'Only the combined original corpus candidate')
    plan = admission(AP)
    route = build_route(plan, output)
    primary = None
    try:
        route.run(mode, output)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if route.runtime.power is not None: route.runtime.power.close()
        except BaseException as secondary:
            handler = load(BINDING2, 'retained_sampler_secondary_handler')
            handler.retain_secondaries(primary, [('sampler_cleanup', secondary)])
            if primary is None: raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--mode', choices=('candidate',))
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan in APS.values() and args.mode and args.output, 'Exact independently admitted combined continuous worker')
        AP = args.plan; run(args.mode, args.output)
