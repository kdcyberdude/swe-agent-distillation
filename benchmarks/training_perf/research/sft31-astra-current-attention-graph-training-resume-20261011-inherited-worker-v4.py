"""Default-off paired warm/reset/Adam1 native incoming-gradient capture."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import textwrap
from types import FunctionType

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
PREFIX = 'sft31-astra-reverse-prefetch-resume-20261011-'
PREP = HERE / 'sft31-astra-reverse-prefetch-resume-20261011-preparation-v1.json'
APS = {arm: HERE / ('sft31-astra-reverse-prefetch-resume-20261011-admitted-' + arm + '-v1.json') for arm in ('control', 'candidate')}
QUALIFICATION = dict(numerical=False, finite=False, pilot_quality=False,
    training_quality=False, performance=False, fit=False, gain=False)
COST = dict(GPUs=list(range(6)), CPU_threads=24, worker_threads=4,
    RAM_bytes=180 * 2**30, arm_seconds_max=300,
    observer_clone_bytes_per_arm=319881216, artifact_bytes_per_arm=384 * 2**20,
    source_metadata_bytes=128 * 2**20, metadata_bytes=32 * 2**20,
    metadata_single_bytes=2 * 2**20)
EXPORT_BEFORE = '''    if args.trajectory:
        from training_state import export_training_state
        export_training_state(parameters, parameter_names, optimizer, args.output, rank,
                              gather_adapters=args.export_adapters)'''
EXPORT_AFTER = '''    if args.trajectory:
        _numerical_capture.export(parameters, parameter_names, optimizer, args.output, rank)'''

def require(value, message):
    if not value:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metadata(path):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.stat().st_size <= COST['metadata_single_bytes'], 'Canonical bounded metadata')
    return json.loads(path.read_text())

def pinned(ref):
    require(set(ref) == {'path', 'bytes', 'sha256'} and Path(ref['path']).stat().st_size == ref['bytes']
            and sha(ref['path']) == ref['sha256'], 'Exact root/source metadata pin')
    return metadata(ref['path'])

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def provider(prep, arm):
    ref = prep['arms'][arm]['worker']
    require(sha(ref['path']) == ref['sha256'] and Path(ref['path']).stat().st_size == ref['bytes'],
            'Exact unchanged original-six provider')
    return load(ref['path'], 'numerical_private_' + arm)

def admission(path, prep=None, base=None):
    path = Path(path).resolve()
    arm = next((key for key, value in APS.items() if value == path), None)
    require(arm is not None, 'Exact canonical root numerical AP')
    prep = metadata(PREP) if prep is None else prep
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and prep['cost'] == COST and prep['qualification'] == QUALIFICATION,
            'Frozen capture-only source preparation')
    base = provider(prep, arm) if base is None else base
    base_ref = prep['arms'][arm]['AP']
    pinned(base_ref)
    earned = base.admission(Path(base_ref['path']))
    plan = metadata(path)
    changed = {'schema', 'job_label', 'source_sha256', 'numerical_capture', 'budget'}
    require(set(plan) == set(earned) | {'numerical_capture'}
            and all(plan[key] == value for key, value in earned.items() if key not in changed)
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Unchanged admitted math/corpus/initializer/checkpoint/optimizer/resources; explicit capture envelope only')
    require(plan['budget'] == bounded_budget(earned['budget']), 'Exact smaller scheduling-screen budget')
    capture = plan['numerical_capture']
    require(plan['schema'] == 'sft31_root_admitted_numerical_capture_v1'
            and plan['job_label'] == prep['arms'][arm]['job_label']
            and set(capture) == {'contract', 'root_source_review', 'root_cost', 'current_authority'}
            and capture['contract'] == prep['capture_contract']
            and capture['contract']['qualification'] == QUALIFICATION,
            'Exact capture endpoint/export/lifetime contract; no quality or fit promotion')
    review = pinned(capture['root_source_review'])
    require(review['source_review_passed'] is True and review['blockers'] == []
            and review['all_qualification_held'] is True
            and review['reviewed_source_sha256'] == prep['source_sha256'], 'Complete published capture source map')
    expected = {**earned['source_sha256'], **prep['owned_source_sha256'],
        str(PREP): sha(PREP), capture['root_source_review']['path']: capture['root_source_review']['sha256'],
        capture['root_cost']['path']: capture['root_cost']['sha256'],
        capture['current_authority']['path']: capture['current_authority']['sha256']}
    require(plan['source_sha256'] == expected, 'Exact arm-specific source and metadata union; no arbitrary superset')
    for name, digest in expected.items():
        require(sha(name) == digest, 'Frozen numerical source/authority: ' + name)
    cost = pinned(capture['root_cost'])
    require(cost['schema'] == 'sft31_root_numerical_capture_cost_v1' and cost['approved'] is True
            and cost['limits'] == COST, 'Root declared bounded capture decision')
    authority = pinned(capture['current_authority'])
    require(authority['schema'] == 'sft31_root_numerical_capture_current_authority_v1'
            and authority['passed'] is True and authority['GPU_UUIDs'] == earned['GPU_UUIDs']
            and authority['GPUs'] == list(range(6)) and authority['exclusive_six_GPU'] is True
            and authority['no_competing_GPU_work'] is True and authority['unresolved_ownership'] is False
            and authority['CPU_threads'] == 24 and authority['worker_threads'] == 4
            and authority['checkpoint_identity'] == earned['checkpoint_identity']
            and authority['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'Fresh root full-six authority and exact current checkpoint; no assumed idle ownership')
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(authority['created_utc'])).total_seconds()
    require(0 <= age <= 60, 'Current authority at entry; actual nested lease guards remain mandatory')
    return arm, plan, earned, base

def endpoint_source(native_class, parent_class, namespace, capture, placement=None):
    original_complete = textwrap.dedent(inspect.getsource(native_class.complete))
    original_account = textwrap.dedent(inspect.getsource(native_class.account))
    changes = (('step >= 6', 'step >= 1'), ('step == 6)', 'step == 1)'),
        ("all(len(r) == 6 for r in rows)", "all(len(r) == 1 for r in rows)"),
        ('accounting = dict(updates=6,', 'accounting = dict(updates=1,'))
    complete, account = original_complete, original_account
    require(issubclass(parent_class,native_class) and list(inspect.signature(native_class.complete).parameters)==['self','step','row'] and list(inspect.signature(parent_class.complete).parameters)==['self','step','row'], 'Exact native and parent two-argument warm API')
    require(complete.count('return super().complete(0, row, {}, {})')==1, 'One native four-argument cohort delegation')
    complete=complete.replace('return super().complete(0, row, {}, {})','return super().complete(0, row)',1)
    require(complete.count('step >= 6') == 2 and complete.count('step == 6)') == 1
            and account.count(changes[2][0]) == 1 and account.count(changes[3][0]) == 1,
            'Exact integration stop/account endpoint seams only')
    for before, after in changes[:2]:
        complete = complete.replace(before, after)
    for before, after in changes[2:]:
        account = account.replace(before, after, 1)
    inverse_complete, inverse_account = complete, account
    for before, after in reversed(changes[:2]):
        inverse_complete = inverse_complete.replace(after, before)
    for before, after in reversed(changes[2:]):
        inverse_account = inverse_account.replace(after, before, 1)
    inverse_complete=inverse_complete.replace('return super().complete(0, row)','return super().complete(0, row, {}, {})',1)
    require(inverse_complete == original_complete and inverse_account == original_account,
            'Whole native complete/account inverse; warm/reset, collectives, norm/clip and Adam unchanged')
    if placement is not None:
        complete = complete.replace('    if step == 0:',
            "    require(row['placement_witness']==_placement.witness(_placement.prior.load_policy(),row['batch_index'],self.rank), 'Exact selected example on warm and Adam1')\n    if step == 0:", 1)
    account += "\n    result.update(numerical_capture_only=True, performance_qualified=False, numerical_qualified=False, capture_timing_excluded_from_performance=True)\n    result['measured_loop'].update(profiling_diagnostic=True, throughput_comparable=False, numerical_capture=True)\n"
    marker = '''def marker(self, step, batch, digest, initial_sha, targets):
    super().marker(step, batch, digest, initial_sha, targets)
    _numerical_capture.marker(step, batch, digest, initial_sha, targets)
'''
    source = 'class NumericalRuntime(_parent):\n' + textwrap.indent(complete + '\n' + account + '\n' + marker, '    ')
    scope = {**namespace, '_parent': parent_class, '_numerical_capture': capture, '_placement': placement}
    exec(compile(source, str(ENTRY) + ':one_Adam_endpoint_inverse', 'exec'), scope)
    return scope['NumericalRuntime'], dict(complete=complete, account=account,
        original_complete=original_complete, original_account=original_account)

def capture_tensor_source(source):
    require(source.count(EXPORT_BEFORE) == 1 and '_numerical_capture.export' not in source,
            'One post-training diagnostic export replacement')
    changed = source.replace(EXPORT_BEFORE, EXPORT_AFTER, 1)
    require(changed.replace(EXPORT_AFTER, EXPORT_BEFORE, 1) == source,
            'Whole tensor inverse; only terminal export differs')
    return changed

def build_route(arm, plan, earned, base, output, prep):
    capture_module = load(HERE / (PREFIX + 'observer-v1.py'), 'private_first_local_observer')
    if arm == 'candidate':
        placement = base._placement
        example = placement.witness(placement.prior.load_policy(), 0, int(os.environ['LOCAL_RANK']))
        parent, ready = base.PlacementRuntime, base._ready
        native = ready.tp.Runtime
    else:
        placement = None
        example = deepcopy(earned['original_corpus']['batches'][0]['per_rank'][int(os.environ['LOCAL_RANK'])])
        parent, ready = base.Runtime, base._control_ready
        native = base.tp.Runtime
    capture = capture_module.Capture(arm, plan, output, example)
    runtime_class, endpoint = endpoint_source(native, parent, native.complete.__globals__, capture, placement)
    namespace = {**base.build_route.__globals__, 'ENTRY': ENTRY, 'AP': APS[arm], 'PREP': PREP,
        'admission': lambda path: admission(path, prep, base)[1],
        ('PlacementRuntime' if arm == 'candidate' else 'Runtime'): runtime_class}
    require(arm == 'candidate', 'Current placement/cache route only')
    namespace['_ready'] = reverse_ready(ready, plan)
    namespace['PlacementRuntime'] = reverse_runtime(runtime_class)
    factory = FunctionType(base.build_route.__code__, namespace, 'build_route')
    route = factory(earned, output)
    require(any(cls.__name__ == 'ReverseLayerProtocol' for cls in route.cache_protocol.__mro__), 'Actual cache protocol inherits reverse builder before install')
    original_ready = route.route.raw_training_ready
    def ready_capture(policy):
        original_ready(policy)
        capture.install(policy, route.runtime)
    route.namespace['raw_training_ready'] = ready_capture
    route.route.raw_training_ready = ready_capture
    previous = route.namespace['training_source']
    def tensor_source(source, mode):
        original = previous(source, mode)
        require(hashlib.sha256(original.encode()).hexdigest() == prep['arms'][arm]['tensor_sha256'],
                'Exact original control or selected replay tensor body')
        return capture_tensor_source(original)
    route.namespace['training_source'] = tensor_source
    for name, target in (('raw_outer_source', 'globals_'), ('route_main_source', 'namespace')):
        original = route.namespace[name]
        anchor = target + '.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        def compiled(source, _original=original, _anchor=anchor, _target=target):
            changed = _original(source)
            require(changed.count(_anchor) == 1, 'Exact actual compiler capture callback seam')
            return changed.replace(_anchor, _anchor + '\n    ' + _target + '.update(_numerical_capture=_numerical_capture)', 1)
        route.namespace[name] = compiled
    route.namespace.update(_numerical_capture=capture, __file__=str(ENTRY), AP=APS[arm], PREP=PREP,
        admission=namespace['admission'])
    route.namespace['queued_leases'] = FunctionType(route.namespace['queued_leases'].__code__, route.namespace, 'queued_leases')
    route.run = FunctionType(route.route.run.__code__, route.namespace, 'run')
    route.numerical_capture, route.numerical_endpoint_sources = capture, endpoint
    return route

def run(plan_path, output):
    prep = metadata(PREP)
    arm, plan, earned, base = admission(plan_path, prep)
    output = Path(output)
    require(output.is_absolute() and output.resolve() == output and not output.is_symlink(), 'Canonical root output')
    route = build_route(arm, plan, earned, base, output, prep)
    primary = None
    try:
        route.run('candidate', output)
        require(route.numerical_capture.exported, 'Capture publication is required for diagnostic success')
        total = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
        require(total <= COST['artifact_bytes_per_arm'], '1GiB total sampled final artifact envelope')
    except BaseException as error:
        primary = error
        raise
    finally:
        failures = []
        for name, callback in (('native_capture_restore', route.numerical_capture.restore),
                              ('power_sampler_close', None if route.runtime.power is None else route.runtime.power.close)):
            if callback is not None:
                try:
                    callback()
                except BaseException as error:
                    failures.append((name, error))
        if failures:
            if primary is None:
                raise failures[0][1]
            for name, error in failures:
                primary.add_note(name + ': ' + type(error).__name__ + ': ' + str(error))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--mode', choices=('candidate',))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0,"capture_only":true}')
        return
    require(args.plan in APS.values() and args.mode == 'candidate' and args.output,
            'Exact new physical worker/AP arguments before any provider')
    run(args.plan, args.output)

# Native main delayed until targeted source callbacks are installed.
