"""CPU43/source-only large SFT observer integration proof; no framework/AP/data."""
import contextlib
import copy
from datetime import timedelta
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
HERE = Path(__file__).resolve().parent
OUT = HERE / 'baseline32k-large-SFT600-observer-CPUproof-v1.json'
PREP = HERE / 'baseline32k-large-SFT600-observer-PREP-v1.json'
BEGAN = time.monotonic(); CHECKS = []


def check(value, message):
    if not value:
        raise AssertionError(message)
    CHECKS.append(message)


def rejects(function, message):
    try:
        function()
    except (ValueError, AssertionError):
        CHECKS.append(message)
    else:
        raise AssertionError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / 'baseline32k-large-SFT600-observer-worker-v1.py', 'CPU_only_observer_integration_worker')
controller = load(HERE / 'baseline32k-large-SFT600-observer-controller-v1.py', 'CPU_only_observer_integration_controller')
builder = load(HERE / 'baseline32k-large-SFT600-observer-PREP-build-v1.py', 'CPU_only_observer_integration_builder')
prep = builder.build()
PREP.write_text(json.dumps(prep, separators=(',', ':'), allow_nan=False) + '\n')
plan = copy.deepcopy(prep)
plan.update(default_off=False, dispatch_allowed=True, root_admission=dict(admitted=True,
    attempt_id='0123456789abcdef0123456789abcdef', review=dict(path='metadata-only-not-opened', sha256='a'*64)))
check(worker.validate_plan(prep, plan) is plan, 'Actual new/original operation and exact diagnostic admission guards')
for name in ('admission', 'queue_sources', 'rank_leases'):
    check(getattr(worker, name).__globals__['AP'] == worker.AP
          and getattr(worker, name).__globals__['PREP'] == PREP
          and getattr(worker, name).__globals__['ENTRY'] == worker.ENTRY,
          'Actual ' + name + ' private AP/PREP/entry namespace')
check(worker.native.AP != worker.AP and worker.native.PREP != PREP
      and worker.native.ENTRY != worker.ENTRY, 'Original frozen admission/worker routes untouched')
mutations = 0
for field in ('operation', 'cost', 'observer'):
    for key, value in plan[field].items():
        bad = copy.deepcopy(plan)
        bad[field][key] = (not value) if isinstance(value, bool) else '__MUTATED_SOURCE_PROOF__'
        rejects(lambda bad=bad: worker.validate_plan(prep, bad), 'Protected ' + field + '.' + key + ' mutation rejects')
        mutations += 1
for key in ('timeout_seconds', 'GPU_UUIDs', 'job_label', 'source_sha256', 'budget_basis'):
    bad = copy.deepcopy(plan); bad[key] = '__MUTATED_SOURCE_PROOF__'
    rejects(lambda bad=bad: worker.validate_plan(prep, bad), 'Protected ' + key + ' mutation rejects')
    mutations += 1
bad = copy.deepcopy(plan); bad['common_start_ns'] = 123
rejects(lambda: worker.validate_plan(prep, bad), 'Preregistered clock field rejected by actual plan guard')
check(worker.finished(0, 1, {}, {}, worker.STAGE) and not worker.finished(1, 1, {}, {}, worker.STAGE),
      'Capacity stop selects rank0 after one original measured update')
stop, start = dict(monotonic_seconds=900.), dict(monotonic_seconds=300.)
check(worker.finished(0, 2, stop, start, 'full600') and not worker.finished(0, 1, stop, start, 'full600')
      and worker.complete(start, stop, 2, 'full600'), 'Unadmitted full600 source preserves original stopping predicates')
bridge = worker.Bridge(plan, HERE, 0, sink=lambda *args: None)
bound = worker.bind_run(worker.original_run, bridge)
full_bound = worker.bind_run(worker.original_run, bridge, stage='full600')
check(bound.sft600_source_inverse_verified and full_bound.sft600_source_inverse_verified
      and controller.main.sft600_source_inverse_verified, 'Complete actual native worker/controller source inverses in both declared source stages')
private_run = dict(zip(bound.__code__.co_freevars, (cell.cell_contents for cell in bound.__closure__)))['function']
check(private_run.__globals__['rank_leases'] is worker.rank_leases
      and private_run.__globals__['_observer_stage'] == worker.STAGE,
      'Actual compiled worker retains new entry/lease routing and explicit capacity mode')
check(bridge.inner is None and bridge.ingress_record is None, 'No observer clock or events before real measured-start seam')


class HostStore:
    """In-memory metadata standin for the installed public Store.wait overload."""
    def __init__(self):
        self.values = {}; self.condition = threading.Condition(); self.waits = []


class PrefixStore:
    def __init__(self, prefix, store):
        self.prefix, self.store = prefix, store
    def set(self, key, value):
        with self.store.condition:
            self.store.values[self.prefix + key] = value.encode() if isinstance(value, str) else value
            self.store.condition.notify_all()
    def get(self, key):
        return self.store.values[self.prefix + key]
    def wait(self, keys, timeout):
        assert timeout == timedelta(seconds=10)
        with self.store.condition:
            self.store.waits.append((self.prefix, tuple(keys), timeout.total_seconds()))
            end = time.monotonic() + 2
            while not all(self.prefix + key in self.store.values for key in keys):
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise ValueError('Metadata fixture timeout')
                self.store.condition.wait(remaining)


store = HostStore(); dist = SimpleNamespace(PrefixStore=PrefixStore)
receipts = []; receipts_lock = threading.Lock()
def sink(path, value):
    with receipts_lock:
        receipts.append((path.name, value))
bridges = [worker.Bridge(plan, HERE, rank, sink=sink) for rank in range(6)]
for item in bridges:
    item.attach(object()); item.prepared_work = {start: [1, 2] for start in range(0, 60, 4)}
    item.set_update(0)
    called = []
    item.synchronize(lambda: called.append('original_fence'))
    check(item.inner is None and called == ['original_fence'], 'Warmup has no observer event and invokes only original fence')
    item.set_update(1)
errors = []
def ingress(item):
    try:
        item.ingress(dist, store, {'monotonic_seconds': time.monotonic()})
    except BaseException as error:
        errors.append(type(error).__name__ + ':' + str(error))
threads = [threading.Thread(target=ingress, args=(item,)) for item in bridges]
for thread in reversed(threads):
    thread.start()
for thread in threads:
    thread.join(timeout=3)
check(not errors and all(not thread.is_alive() for thread in threads), 'Actual host ingress method admits all6 metadata participants before objective')
starts = {item.inner.common_start_ns for item in bridges}
check(len(starts) == 1 and all(item.ingress_record['local_ingress_wait_ns'] >= 0
      and item.ingress_record['common_scope_ingress_overhead_ns'] >= 0 for item in bridges),
      'Single actual rank0-published clock and separately counted common-scope host ingress waits')
check(len(store.values) == 7 and len(store.waits) == 12
      and all(item.inner.update == 1 for item in bridges), 'One clock/six acknowledgements; no new GPU collective or store timeout mutation')
for item in bridges:
    rejects(lambda item=item: item.ingress(dist, store, start), 'Duplicate actual ingress rejects')
    item.close()
check(len(receipts) == 6 and all(not value['capture_complete'] and value['ingress'] is not None
      for _, value in receipts), 'Metadata-only ingress cannot certify actual600 capture')

# Exercise the actual controller receipt guard using bounded memory-only files.
class MemoryFile:
    def __init__(self, name):
        self.name = name
    def is_file(self):
        return self.name in files
    def stat(self):
        return SimpleNamespace(st_size=len(json.dumps(files[self.name])))
    def read_text(self):
        return json.dumps(files[self.name])
class MemoryOutput:
    def __truediv__(self, name):
        return MemoryFile(name)
files, results = {}, []
for rank in range(6):
    rows = [dict(unit=f'large_native_layers_{start}_{start+3}', phase=phase, useful_flops=0 if phase == 'replay' else 1,
                 completed=True) for start in range(0, 60, 4) for phase in ('forward', 'backward', 'replay')]
    rows += [dict(unit='large_original_selected_head_chunk', phase=phase, useful_flops=2,
                  completed=True) for phase in ('forward', 'backward')]
    files[f'rank{rank}.SFT600-observer.json'] = dict(stage=worker.STAGE, capacity_screen_completed=True,
        capture_complete=False, run_failed=False, rank=rank, gpu_UUIDs=plan['GPU_UUIDs'], records=rows,
        capture_disabled=False, ingress=dict(attempt_id=plan['root_admission']['attempt_id'],
            common_start_ns=1, common_start_UTC_ns=2, local_ingress_wait_ns=3))
    files[f'rank{rank}.result.json'] = dict(optimizer_steps=1, raw_gathers=240,
        all220_LoRA_gradients=True, cleanup_complete=True, arithmetic=dict(useful_model_training_flops_estimate=34))
    results.append(dict(rows=[{}, dict(optimizer_step=1, target_tokens=7)]))
read_original = controller.worker.read
controller.worker.read = lambda path: files[path.name]
try:
    check(len(controller.validate_observer_outputs(MemoryOutput(), results, plan)) == 6,
          'Actual controller guard admits complete scalar group/head/counter/cleanup receipt fixture')
    value = files['rank2.SFT600-observer.json']; value['ingress']['common_start_ns'] = 99
    rejects(lambda: controller.validate_observer_outputs(MemoryOutput(), results, plan), 'Actual controller rejects divergent common clocks')
    value['ingress']['common_start_ns'] = 1; value['capture_disabled'] = True
    rejects(lambda: controller.validate_observer_outputs(MemoryOutput(), results, plan), 'Actual controller rejects incomplete observer capture')
    value['capture_disabled'] = False; files['rank2.result.json']['raw_gathers'] = 120
    rejects(lambda: controller.validate_observer_outputs(MemoryOutput(), results, plan), 'Actual controller rejects missing warmup/measured native gathers')
finally:
    controller.worker.read = read_original

for function in (worker.main, controller.main):
    argv = sys.argv; sys.argv = ['default-off-source-proof']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            function()
        check(json.loads(output.getvalue())['default_off'] is True, 'Actual entry default-off exits before admission/framework')
    finally:
        sys.argv = argv
for name in ('baseline32k-large-SFT600-observer-worker-v1.py', 'baseline32k-large-SFT600-observer-controller-v1.py'):
    result = subprocess.run([sys.executable, '-B', str(HERE/name), '--help'],
                            capture_output=True, text=True, timeout=10)
    check(result.returncode == 0, 'Actual new entry help returns without framework: ' + name)
check(not any(name.split('.')[0] in ('torch', 'transformers', 'numpy', 'pynvml') for name in sys.modules),
      'Entire source/guard proof imports no framework/NVML')
frozen = {'baseline32k-SFT600-observer-v1.py':'a6852d410bd0dbd6f578b0c3b29cadb1509abd689d988c223299ae365824566d',
    'baseline32k-SFT600-observer-CPUproof-v1.py':'dae7f9663e0f29fc0eaa211a3496895112da93317fd4d308954c8d828fed0477',
    'baseline32k-SFT600-observer-CPUproof-v1.json':'c331cbc323f3fa0525737721e1a1a24cde30d093df193317ca07c3669f524c5b'}
check(all(hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest for name,digest in frozen.items()),
      'Committed frozen3 observer/proof files unchanged')
elapsed = time.monotonic() - BEGAN
check(elapsed < 120, 'CPU-only proof bound120s')
pins = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
    (HERE/'baseline32k-large-SFT600-observer-worker-v1.py', HERE/'baseline32k-large-SFT600-observer-controller-v1.py',
     HERE/'baseline32k-large-SFT600-observer-PREP-build-v1.py', Path(__file__), PREP,
     HERE/'baseline32k-large-sft-sustained-worker-v1.py', HERE/'baseline32k-large-sft-sustained-controller-v1.py',
     HERE/'baseline32k-SFT600-observer-v1.py', HERE/'baseline32k-inference600-observer-v1.py')}
receipt = dict(schema='baseline32k_large_SFT600_observer_integration_CPUproof_v1', passed=True, checks=CHECKS,
    protected_mutations=mutations, source_sha256=pins, cpu=43, elapsed_seconds=elapsed,
    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, framework_imports=0, GPU_calls=0,
    actual_ingress_method_exercised=True, host_store_fixture='Six scalar in-memory participants; installed public wait overload inspected, not imported',
    actual_native_tensor_forward_backward=False, AP_or_dispatch=False, model_or_input_payload_reads=False,
    source_inverse_verified=True, original_workers_changed=False, diagnostic_stage=worker.STAGE,
    held_PREP=True, measurement_ready=False, numerical_qualified=False, performance_overhead_qualified=False,
    unknowns=['Actual PrefixStore runtime and CUDA event/stream completion', 'Native first forward/backward/head/group coverage and event-capacity overhead',
        'First-screen wall time/allocator capacity within retained historical budget', 'True600 capture/fullscope PM counters and training quality'])
OUT.write_text(json.dumps(receipt, separators=(',', ':'), allow_nan=False)+'\n')
print(json.dumps(dict(passed=True, checks=len(CHECKS), protected_mutations=mutations, elapsed_seconds=elapsed,
    PREP_sha256=hashlib.sha256(PREP.read_bytes()).hexdigest(), proof_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
    proof_bytes=OUT.stat().st_size)))
