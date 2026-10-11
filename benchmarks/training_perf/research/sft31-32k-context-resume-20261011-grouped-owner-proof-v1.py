"""Six-rank CPU mocks: common DAG, readiness, retirement and failure retention."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import uuid


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


class Store:
    def __init__(self): self.values = {}; self.lock = threading.RLock()
    def compare_set(self, key, old, new):
        with self.lock:
            value = self.values.get(key, b'')
            if value == old: self.values[key] = new; return new
            return value
    def check(self, keys):
        with self.lock: return all(key in self.values for key in keys)
    def get(self, key):
        with self.lock: return self.values[key]


class Backend:
    def __init__(self, rank, fault=None):
        self.rank, self.fault = rank, fault
        self.slots = [dict(state='RETIRED', epoch=0) for _ in range(4)]
        self.collectives = []; self.retired = []; self.failed = False; self.drains = 0; self.leases = []
    def fail(self, stage):
        if self.fault == (self.rank, stage): raise RuntimeError('Injected ' + stage)
    def drain(self):
        self.drains += 1
        self.fail('drain_' + str(self.drains))
    def check_peak(self): self.fail('peak')
    def check_input(self, row):
        assert self.slots[row['slot']]['state'] == 'RETIRED', 'Cannot overwrite live graph weight storage'
    def gather(self, row):
        self.check_input(row)
        slot = self.slots[row['slot']]; slot.update(state='INFLIGHT', epoch=row['epoch'])
        self.collectives.append((row['epoch'], row['layer']))
        self.fail('gather_' + str(row['layer']))
    def make_ready(self, row):
        assert self.slots[row['slot']]['state'] == 'INFLIGHT'
        self.fail('ready_' + str(row['layer']))
        self.slots[row['slot']]['state'] = 'READY'
    def validate(self, row):
        self.fail('identity')
        assert self.slots[row['slot']] == dict(state='READY', epoch=row['epoch'])
    def select(self, layer, row):
        assert row['input_ready']; self.validate(row)
    def lease(self, layer, row):
        assert row['input_ready'] and not row['consumers_complete'] and not row['storage_retired']
        self.validate(row); self.leases.append(layer)
    def end_lease(self, layer, row): assert self.leases.pop() == layer
    def clear_prepared(self): self.fail('clear_prepared')
    def retire(self, row):
        assert not self.leases and row['input_ready'] and row['consumers_complete'] and not row['storage_retired']
        self.slots[row['slot']]['state'] = 'RETIRED'; self.retired.append((row['epoch'], row['layer']))
    def retain_after_failure(self, error): self.failed = True


def main():
    assert os.sched_getaffinity(0) == {44}
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    sys.dont_write_bytecode = True; began = time.monotonic(); reads = 0
    def audit(event, args):
        nonlocal reads
        if event == 'import': assert args[0].split('.')[0] not in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml')
        if event in ('subprocess.Popen', 'socket.connect'): raise AssertionError('CPU source only')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])); mode = args[1]
            if isinstance(mode, str) and not any(c in mode for c in 'wax+') and path.is_file():
                size = path.stat().st_size
                assert path.suffix not in ('.safetensors', '.pt', '.pth', '.bin') and size < 2**20 and reads + size < 32 * 2**20
                reads += size
    sys.addaudithook(audit)
    here = Path(__file__).resolve().parent; prefix = 'sft31-32k-context-resume-20261011-grouped-owner-'
    module = load(here / (prefix + 'cursor-v1.py'), 'group_cursor')
    # Compile all runtime code without loading a framework.
    for name in ('transport-v1.py', 'fixture-v1.py'):
        ast.parse((here / (prefix + name)).read_text())
    original = here / 'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py'
    source = original.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == '4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98'
    tree = ast.parse(source)
    owner_function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'owner_function')
    cls = next(n for n in owner_function.body if isinstance(n, ast.ClassDef))
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    text = ast.get_source_segment(source, forward)
    assert 'save_for_backward' not in text and 'ctx.spec, ctx.owner_generation = dict(spec), owner.generation' in text

    def cohort(groups, fault=None):
        store = Store(); attempt = uuid.uuid4().hex; outputs = {}; lock = threading.Lock()
        def run(rank):
            backend = Backend(rank, fault)
            weights = module.GroupWeights(backend, module.CohortGate(store, rank, attempt, timeout=3), groups=groups, enabled=True)
            error = None
            try:
                for phase, start in weights.cursor.windows:
                    weights.begin(phase, start)
                    if phase == 'forward':
                        for layer in range(start, start + 4): weights.enter_layer(layer)
                    else:
                        # A descriptor-only native VJP may precede saved-tensor
                        # unpack. It uses a ready retained layer, no new gather.
                        before = len(backend.collectives)
                        with weights.vjp(start + 3): pass
                        assert len(backend.collectives) == before
                        with weights.recompute():
                            for layer in range(start, start + 4): weights.enter_layer(layer)
                        for layer in range(start + 3, start - 1, -1):
                            weights.enter_layer(layer)
                            before = len(backend.collectives)
                            with weights.vjp(layer):
                                assert len(backend.collectives) == before
                        weights.backward_complete()
                    weights.retire()
            except BaseException as caught: error = str(caught)
            with lock: outputs[rank] = (weights, backend, error)
        threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(6)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(12)
        assert all(not thread.is_alive() for thread in threads), 'Bounded six-rank mock completion'
        assert len(outputs) == 6
        return outputs

    full = cohort(tuple(range(0, 60, 4)))
    assert all(error is None and not backend.failed and weights.cursor.index == 30 for weights, backend, error in full.values())
    ledgers = [backend.collectives for _, backend, _ in full.values()]
    assert all(ledger == ledgers[0] and len(ledger) == 120 for ledger in ledgers)
    assert all(len(backend.retired) == 120 for _, backend, _ in full.values())
    failures = []
    for rank in range(6):
        for stage in ('gather_58', 'ready_58', 'drain_2', 'clear_prepared'):
            outputs = cohort((56,), (rank, stage))
            assert all(error and backend.failed and weights.failed for weights, backend, error in outputs.values())
            # Failure cuts all occur in the first window; not one slot retires.
            assert all(not backend.retired for _, backend, _ in outputs.values())
            failures.append(dict(rank=rank, stage=stage, all_six_failed_and_retained=True))

    # Single-process misuse checks avoid pretending to test autograd/CUDA.
    def gate(event, error):
        if error: raise error
    backend = Backend(0); weights = module.GroupWeights(backend, gate, groups=(56,), enabled=True)
    weights.begin('forward', 56)
    try: weights.retire()
    except ValueError: pass
    else: raise AssertionError('Input ready is not storage retired')
    try: backend.gather(weights.rows[56])
    except AssertionError: pass
    else: raise AssertionError('Live raw slot overwritten')
    for layer in range(56, 60): weights.enter_layer(layer)
    weights.retire(); weights.begin('backward', 56)
    with weights.recompute():
        for layer in range(56, 60): weights.enter_layer(layer)
    for layer in range(59, 55, -1):
        weights.enter_layer(layer)
        with weights.vjp(layer): pass
    with weights.vjp(56):
        try: weights.backward_complete()
        except ValueError: pass
        else: raise AssertionError('Active VJP cannot retire')
    try: weights.retire()
    except ValueError: pass
    else: raise AssertionError('Backward return must be explicit')
    weights.backward_complete(); weights.retire()

    report = dict(schema='serial_group4_owner_CPU_lifetime_proof_v1', passed=True,
        framework_imported=False, GPU_calls=0, actual_autograd_or_FSDP=False,
        full_model_bound=False, native_context_descriptor_only=True,
        all_six_common_DAG=True, modeled_raw_collectives_per_forward_backward_pass=120,
        native_VJP_extra_collectives=0, four_distinct_raw_slots=True,
        separate_input_ready_consumers_complete_storage_retired=True,
        failures=failures, unsafe_retirement_and_overwrite_rejected=True,
        source_bytes_read=reads, seconds=time.monotonic()-began)
    (here / (prefix + 'proof-v1.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
