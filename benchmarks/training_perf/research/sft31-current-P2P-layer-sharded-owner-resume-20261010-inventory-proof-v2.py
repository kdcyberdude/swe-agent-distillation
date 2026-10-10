"""Focused V2 primary/cap/partial-install regressions on real new helper/entry."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import MethodType, SimpleNamespace

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
refs, total, checks = [], 0, []


def read(path):
    global total
    raw = path.read_bytes(); total += len(raw); assert total <= 32 * 2**20
    refs.append({"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return raw


def load(path, name):
    read(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check(ok, label):
    assert ok, label
    checks.append(label)


def main():
    start = time.perf_counter()
    assert os.sched_getaffinity(0) == {45} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); signal.alarm(60)
    inherited_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    opened_bytes = 0
    def audit(event, args):
        nonlocal opened_bytes
        if event == 'open' and isinstance(args[0], (str, bytes)) and args[1] is not None and 'r' in args[1]:
            path = Path(os.fsdecode(args[0]))
            if str(H) in str(path):
                assert path.suffix != '.safetensors' and path.name != 'sft_31b_short_varying_quality_v1.json'
                if path.is_file(): opened_bytes += path.stat().st_size
                assert opened_bytes <= 32 * 2**20
    sys.addaudithook(audit)
    read(Path(__file__).resolve())
    helper = load(H / (PREFIX + 'inventory-helper-v2.py'), 'actual_scalar_helper_V2')
    entry = load(H / (PREFIX + 'inventory-entry-v2.py'), 'actual_scalar_entry_V2')
    controller = load(H / (PREFIX + 'inventory-controller-v2.py'), 'actual_scalar_controller_V2')
    original = load(H / 'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py', 'actual_owner_V2_inventory_proof')
    g = load(H / 'sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py', 'current_G_scalar_V2_inverse')
    snapshot = read(H / 'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py').decode()
    training = entry.training_source(snapshot, 'candidate')
    stripped = training.replace('                _layer_protocol_phase("forward", repetition, batch_index)\n', '', 1).replace('                _layer_protocol_phase("backward", repetition, batch_index)\n', '', 1)
    check(stripped == g.training_source(snapshot, 'candidate'), 'V2 actual current-G training body exact inverse with only two scalar phase markers')
    old_controller = entry.route.load(H / (PREFIX + 'inventory-controller-v1.py'), 'frozen_controller_V1_compare')
    check(controller.controller_source().replace('inventory-entry-v2.py', 'inventory-entry-v1.py', 1) == old_controller.controller_source(),
          'V2 rendered bounded controller differs only by private V2 entry filename')
    check(entry.route.AP.name.endswith('inventory-admitted-plan-v2.json') and controller.AP == entry.route.AP
          and entry.route.__file__ == str(H / (PREFIX + 'inventory-entry-v2.py')),
          'Actual private entry/controller namespace uses only NEW V2 AP/source path')
    cp = H.parents[1] / '.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py'
    cls = next(x for x in ast.parse(read(cp)).body if isinstance(x, ast.ClassDef) and x.name == '_StopRecomputationError')
    namespace = {}; exec(compile(ast.Module(body=[cls], type_ignores=[]), str(cp), 'exec'), namespace)
    stop = namespace['_StopRecomputationError']()
    marker = object()
    owner = SimpleNamespace(active=True, generation=1,
        torch=SimpleNamespace(autograd=SimpleNamespace(Function=object)),
        native=SimpleNamespace(_native_forward=lambda value, spec: value), validate=lambda spec: None)
    owner.raw = MethodType(lambda self, spec, stem: marker, owner)
    owner.prepared = MethodType(lambda self, spec, device: self.raw(spec, spec['stem']), owner)
    function = original.owner_function(owner)
    def projection(function):
        def forward(module, value): return function.forward(SimpleNamespace(), value, module._actor_native_marlin_spec)
        return forward
    entries = []
    for i in range(410):
        m = SimpleNamespace(_actor_native_marlin_spec={'layer': i % 60, 'stem': 'test' + str(i)})
        m.forward = MethodType(projection(function), m); entries.append((m, None, None, 'test' + str(i)))
    class Layer:
        def __init__(self, index): self.index, self.install_failure = index, None
        def forward(self, value): return value
        def __setattr__(self, name, value):
            if name == 'forward' and getattr(self, 'install_failure', None) is not None:
                error, self.install_failure = self.install_failure, None
                raise error
            object.__setattr__(self, name, value)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[Layer(i) for i in range(60)]))
    saved_raw, saved_backward = owner.raw, function.__dict__['backward']
    observer = helper.Inventory(policy, owner, entries, 0)
    observer.set_phase('forward', 0, 0)
    check(policy.text_model.layers[0].forward(marker) is marker, 'Normal actual V2 wrapper return identity')
    observer.set_phase('backward', 0, 0)
    ctx = SimpleNamespace(spec={'layer': 0, 'stem': 'test0'}, needs_input_grad=(False, False))
    check(function.backward(ctx, marker) == (None, None), 'Actual original private static VJP no-gradient path still invoked')
    observer.events = [None] * 49999
    try: observer.observe('layer', 0, None, lambda: (_ for _ in ()).throw(stop))
    except BaseException as error:
        check(error is stop and observer.failed_event_cap and not observer.frames,
              'Real end-event cap preserves installed checkpoint early-stop primary identity and pops frame')
    else: raise AssertionError('Original early stop lost')
    cap_record = observer.close(False)
    check(cap_record['event_cap_reached'] and cap_record['owned_methods_and_private_class_restored']
          and owner.raw is saved_raw and function.__dict__['backward'] is saved_backward,
          'Cap failure retains partial evidence and restores exact owner/class descriptors')
    install_primary = ValueError('install primary')
    policy.text_model.layers[2].install_failure = install_primary
    try: helper.Inventory(policy, owner, entries, 0)
    except BaseException as error:
        partial = getattr(error, '_layer_protocol_inventory_partial_record', None)
        check(error is install_primary and partial is not None and partial['events'][0][1] == 'install'
              and partial['owned_methods_and_private_class_restored']
              and all('forward' not in x.__dict__ for x in policy.text_model.layers),
              'Actual constructor assignment failure retains primary/partial events and rolls back prior methods')
    else: raise AssertionError('Install failure lost')
    class BrokenNote(ValueError):
        def add_note(self, note): raise RuntimeError('note failed')
    bad_note = BrokenNote('original')
    observer = helper.Inventory(policy, owner, entries, 0); observer.events = [None] * 49999
    try: observer.observe('VJP', 0, 'test0', lambda: (_ for _ in ()).throw(bad_note))
    except BaseException as error:
        check(error is bad_note, 'Broken primary add_note cannot replace original at helper end-cap')
    observer.close(False)
    # Exercise actual V2 entry installation failure retention with signature-bound setup spy.
    r = entry.route; old_ready, old_load, old_write = r.base.raw_training_ready, r.load, r.write
    saved_active = dict(r.ACTIVE); retained = []
    def ready(value): inspect.signature(old_ready).bind(value)
    r.base.raw_training_ready = ready
    r.load = lambda path, name: helper
    class FakePath:
        def __truediv__(self, name): return self
        def stat(self): return SimpleNamespace(st_size=100)
    r.ACTIVE.clear(); r.ACTIVE.update(training_ready=True, rank=0, output=FakePath(), scope=SimpleNamespace(owner=owner, binding=SimpleNamespace(entries=entries)))
    r.write = lambda path, record: retained.append(record)
    policy.text_model.layers[2].install_failure = install_primary
    try: entry.raw_training_ready(policy)
    except BaseException as error:
        check(error is install_primary and len(retained) == 1 and retained[0]['owned_methods_and_private_class_restored']
              and r.INVENTORY is None, 'Actual V2 entry retains constructor partial receipt before successful assignment')
    else: raise AssertionError('Entry install failure lost')
    finally: r.base.raw_training_ready, r.load, r.write = old_ready, old_load, old_write; r.ACTIVE.clear(); r.ACTIVE.update(saved_active)
    @contextmanager
    def route_context(*args): yield
    old_context = r.base.raw_route_context; r.base.raw_route_context = route_context
    r.INVENTORY = helper.Inventory(policy, owner, entries, 0)
    r.write = lambda *args: (_ for _ in ()).throw(OSError('write failed'))
    try:
        with entry.raw_route_context(None, FakePath(), 0, 'candidate', {}): raise bad_note
    except BaseException as error:
        check(error is bad_note and r.INVENTORY is None and owner.raw is saved_raw,
              'Actual outer retention plus broken-note failure preserves primary after restoration')
    finally: r.base.raw_route_context, r.write = old_context, old_write
    check('torch' not in sys.modules, 'No framework imports')
    for name in ['inventory-helper-v1.py', 'inventory-entry-v1.py', 'inventory-controller-v1.py', 'inventory-proof-v1.json']:
        read(H / (PREFIX + name))
    hwm = int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1]) * 1024
    check(hwm <= 512 * 2**20, 'Own process RSS below512MiB')
    result = {'status': 'CPU_V2_PRIMARY_CAP_PARTIAL_INSTALL_AND_CURRENT_G_SOURCE_INVERSE_PASS_RUNTIME_HELD',
        'checks': checks, 'source_and_metadata_registry': refs,
        'scope': 'Actual V2 helper/entry and original owner class with scalar spies; synthetic event-cap and install-failure regressions. No numerical/CUDA/autograd eligibility.',
        'actual_training_updates': 0, 'actual_layer_order': None,
        'resources': {'CPU': 45, 'math_threads': 1, 'CUDA_VISIBLE_DEVICES': '', 'AS_limit_bytes': 512 * 2**20,
            'deadline_seconds': 60, 'logical_source_metadata_bytes_read': total,
            'audited_local_read_open_bytes': opened_bytes, 'read_limit_bytes': 32 * 2**20,
            'peak_RSS_bytes': hwm, 'inherited_launcher_ru_maxrss_bytes': inherited_rss,
            'seconds': time.perf_counter() - start, 'framework_imports': 0, 'tensor_payload_reads': 0, 'GPU_calls': 0}}
    (H / (PREFIX + 'inventory-proof-v2.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'checks': len(checks), 'resources': result['resources']}))


if __name__ == '__main__': main()
