"""Focused original forward/checkpoint/hook mechanics and actual source factory; no CUDA."""
import ast
import contextlib
from copy import deepcopy
import hashlib
import importlib.machinery
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'
READ = Path.read_bytes
cache = {}; source_bytes = 0

def require(value, message):
    if not value: raise ValueError(message)

def read(path):
    global source_bytes
    path = Path(path).absolute(); stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    require(path.suffix in ('.py', '.json', '.md') and stat.st_size <= 2*2**20,
            'Only bounded declared source/metadata')
    if str(path) in cache:
        require(cache[str(path)][0] == identity, 'Cached source unchanged'); return cache[str(path)][1]
    require(source_bytes + stat.st_size <= 32*2**20, '32MiB source/metadata limit')
    raw = READ(path); source_bytes += len(raw); cache[str(path)] = (identity, raw)
    return raw

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def rejected(fn):
    try: fn()
    except (ValueError, AssertionError, KeyError): return
    raise AssertionError('Expected rejection')

class Device:
    type = 'cuda'
    def __init__(self, rank): self.rank = rank
    def __str__(self): return 'cuda:'+str(self.rank)

class Handle:
    def __init__(self, entries, callback): self.entries, self.callback = entries, callback
    def remove(self):
        if self.callback in self.entries: self.entries.remove(self.callback)

class Tensor:
    pointer = 1000
    def __init__(self, shape, device, calls):
        self.shape, self.device, self.calls = tuple(shape), device, calls
        self.dtype = 'torch.bfloat16'; self.requires_grad = True; self.is_sparse = False
        self._version = 0; self.hooks = []
        Tensor.pointer += 1; self.pointer_value = Tensor.pointer
    def numel(self): return math.prod(self.shape)
    def element_size(self): return 2
    def data_ptr(self): return self.pointer_value
    def storage_offset(self): return 0
    def stride(self): return tuple(math.prod(self.shape[i+1:]) for i in range(len(self.shape)))
    def detach(self): return self
    def clone(self, **kw): return Tensor(self.shape, self.device, self.calls)
    def to(self, dtype): require(dtype == self.dtype, 'Original represented BF16 cast'); return self
    def split(self, size, dim):
        require(size == 1024 and dim == -2, 'Native exact chunk split')
        return [Tensor((1, min(1024, self.shape[1]-i), self.shape[2]), self.device, self.calls)
                for i in range(0, self.shape[1], 1024)]
    def __mul__(self, value): self.calls.append(('multiply', value)); return Tensor(self.shape, self.device, self.calls)
    def __add__(self, value):
        require(value.shape == self.shape, 'Native base/adapter add shape')
        self.calls.append(('add',)); return Tensor(self.shape, self.device, self.calls)
    def register_hook(self, callback): self.hooks.append(callback); return Handle(self.hooks, callback)
    def contiguous(self): return self
    def cpu(self): self.calls.append(('diagnostic_D2H',)); return self

class Linear:
    def __init__(self, kind, shape, device, calls, outputs):
        self.kind, self.weight, self.hooks = kind, Tensor(shape, device, calls), []
        self.calls, self.outputs = calls, outputs
    def __call__(self, inputs):
        self.calls.append(('native', self.kind))
        output = Tensor((*inputs.shape[:-1], self.weight.shape[0]), inputs.device, self.calls)
        if self.kind == 'B': self.outputs.append(output)
        for callback in tuple(self.hooks): require(callback(self, (inputs,), output) is None, 'No output replacement')
        return output
    def register_forward_hook(self, callback): self.hooks.append(callback); return Handle(self.hooks, callback)

class RAMPath:
    files = {}
    def __init__(self, path): self.path = str(path)
    def __str__(self): return self.path
    def __fspath__(self): return self.path
    def __truediv__(self, name): return RAMPath(self.path+'/'+str(name))
    def resolve(self): return self
    def __eq__(self, other): return self.path == str(other)
    @property
    def suffix(self): return Path(self.path).suffix
    def with_suffix(self, suffix): return RAMPath(str(Path(self.path).with_suffix(suffix)))
    def exists(self): return self.path in self.files
    def stat(self): return NS(st_size=len(self.files[self.path]))
    def read_bytes(self): return self.files[self.path]
    def rename(self, target):
        require(str(target) not in self.files, 'RAM create-only rename')
        self.files[str(target)] = self.files.pop(self.path)
    def open(self, mode):
        require(mode == 'xb' and not self.exists(), 'Only create-only RAM metadata')
        target = self.path
        class Writer(io.BytesIO):
            def __exit__(self, *args): RAMPath.files[target] = self.getvalue(); self.close()
        return Writer()

def observer_controls(observer, prep):
    batch = json.loads(read(prep['arms']['control']['AP']['path']))['original_corpus']['batches'][0]
    plan = dict(original_corpus={'batches': [batch]}, numerical_capture={'contract': prep['capture_contract']})
    calls, outputs, checkpoint_calls = [], [], []
    device = Device(4)
    torch = ModuleType('torch'); torch.bfloat16 = 'torch.bfloat16'; torch.preserve_format = 'preserve'
    torch.is_grad_enabled = lambda: True
    torch.cat = lambda pieces, dim: Tensor((1, sum(p.shape[1] for p in pieces), pieces[0].shape[-1]), device, calls)
    synchronized = [False]
    class Event:
        def record(self, stream): calls.append(('event', stream))
        def query(self): return synchronized[0]
    def sync(dev): require(dev is device, 'Original CUDA device synchronization'); synchronized[0] = True; calls.append(('sync',))
    torch.cuda = NS(Event=Event, current_stream=lambda dev: 'original_stream', synchronize=sync)
    dist = ModuleType('torch.distributed'); dist.barrier = lambda: calls.append(('barrier',))
    torch.distributed = dist
    chunk_module = ModuleType('qat_chunked_qv_policy_v1'); chunk_module.TOKEN_CHUNK = 1024
    def checkpoint(fn, owner, part, **kw):
        require(kw == {'use_reentrant': False, 'preserve_rng_state': False}, 'Native checkpoint flags unchanged')
        checkpoint_calls.append((fn, owner, part)); return fn(owner, part)
    qv_source = read(observer.QV).decode(); lora_source = read(observer.LORA).decode()
    qv_class = next(n for n in ast.parse(qv_source).body if isinstance(n, ast.ClassDef) and n.name == 'RecomputedLoRA')
    forward = next(n for n in qv_class.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    native = next(n for n in ast.parse(lora_source).body if isinstance(n, ast.FunctionDef) and n.name == 'bf16_lora_forward')
    scope = {'torch': torch, 'checkpoint': checkpoint, '__name__': 'exact_native_source_RAM'}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(observer.QV), 'exec'), scope)
    exec(compile(ast.Module(body=[native], type_ignores=[]), str(observer.LORA), 'exec'), scope)
    class Module:
        def __call__(self, inputs): return self.forward(inputs)
    Module.forward = scope['forward']; original_forward = Module.forward
    modules = {}
    for name, width in observer.TARGETS.items():
        module = Module(); module._original_forward = scope['bf16_lora_forward']; module.scaling = 1
        module.lora_A = Linear('A', (32, 5376), device, calls, outputs)
        module.lora_B = Linear('B', (width, 32), device, calls, outputs)
        module.base_layer = Linear('base', (width, 5376), device, calls, outputs)
        modules[name] = module
    params = [NS(requires_grad=True) for _ in range(220)]
    policy = NS(named_parameters=lambda: [(f'parameter{i}', p) for i, p in enumerate(params)],
        named_modules=lambda: list(modules.items()))
    runtime = NS(rank=4, device=device, completed_updates=0, done=False)
    capture = observer.Capture('control', plan, '/RAM/diagnostic', batch['per_rank'][4])
    fake_safetensors = ModuleType('safetensors'); fake_save = ModuleType('safetensors.torch')
    def save_file(values, path):
        require(synchronized[0] and runtime.done and runtime.completed_updates == 1,
                'No serialization before original Adam1 and quiescence')
        calls.append(('serialized_RAM_standin',))
        RAMPath.files[path] = b'RAM serialization collaborator: no tensor payload claim\n'
    fake_save.save_file = save_file
    inserted = {'torch': torch, 'torch.distributed': dist, 'qat_chunked_qv_policy_v1': chunk_module,
                'safetensors': fake_safetensors, 'safetensors.torch': fake_save}
    require(not any(key in sys.modules for key in inserted), 'No ambient framework or native module')
    old_path = observer.Path
    try:
        sys.modules.update(inserted)
        capture.install(policy, runtime)
        require(Module.forward is capture.installed_forward, 'Actual observer body installed')
        with capture.phase('forward'):
            for module in modules.values(): module(Tensor((1, 1627, 5376), device, calls))
        with capture.phase('backward'): pass
        require(not capture.values and not capture.hook_keys, 'Warmup captures zero')
        checkpoint_calls.clear()
        capture.marker(1, 0, batch['sha256'], 'a'*64, batch['global_target_tokens'])
        rejected(lambda: capture.marker(2, 0, batch['sha256'], 'a'*64, batch['global_target_tokens']))
        before = len(calls)
        with capture.phase('forward'):
            for module in modules.values():
                result = module(Tensor((1, 1627, 5376), device, calls))
                require(result.shape[1] == 1627, 'Actual unchanged chunk/cat output shape')
        native_calls = [v[1] for v in calls[before:] if v[0] == 'native']
        require(native_calls == ['A', 'B', 'base']*8, 'Exact actual BF16 LoRA native call/add order')
        require(len(capture.values) == 32 and len(capture.hook_keys) == 8,
                'Four modules: eight original chunks,32 forward/weight values and8 G hooks')
        count_before = (capture.bytes, len(capture.records))
        with capture.phase('backward'):
            # Both actual checkpoint callable replay and outer module replay have backward phase.
            for fn, module, part in checkpoint_calls: fn(module, part)
            for module in modules.values(): module(Tensor((1, 1627, 5376), device, calls))
            require((capture.bytes, len(capture.records)) == count_before, 'No checkpoint replay operand recapture')
            witnessed = [value for value in outputs if value.hooks]
            require(len(witnessed) == 8, 'Exactly8 original native expand output witnesses')
            for value in reversed(witnessed):
                gradient = Tensor(value.shape, device, calls)
                require(all(fn(gradient) is gradient for fn in tuple(value.hooks)), 'Original incoming gradient returned unchanged')
        require(len(capture.values) == len(capture.records) == 40 and capture.bytes <= observer.MAX_CLONE_BYTES,
                'Exactly40 isolated components, conservative clone bound')
        require(all(v['source_data_ptr'] != v['clone_data_ptr'] for v in capture.records), 'All original source storage isolated')
        first_name = next(iter(modules))
        rejected(lambda: capture.retain(first_name, 0, 'X', Tensor((1, 1024, 5376), device, calls)))
        rejected(lambda: capture.chunk(modules[first_name], 0, Tensor((1, 1024, 5376), device, calls)).__enter__()) if capture.phase_value else None
        state = {id(p): 1 for p in params}
        class Step:
            def __init__(self, value): self.value = value
            def item(self): return self.value
        class States:
            def __getitem__(self, parameter): return {'step': Step(state[id(parameter)])}
        optimizer = NS(state=States())
        rejected(lambda: capture.export(params, capture.names, optimizer, '/RAM/diagnostic', 4))
        runtime.done, runtime.completed_updates = True, 1
        state[id(params[0])] = 0
        rejected(lambda: capture.export(params, capture.names, optimizer, '/RAM/diagnostic', 4))
        state[id(params[0])] = 1
        observer.Path = RAMPath; capture.output = RAMPath('/RAM/diagnostic')
        capture.export(params, capture.names, optimizer, '/RAM/diagnostic', 4)
        require(capture.exported and not capture.values and not capture.events,
                'Retirement only after terminal publication')
        require(calls.index(('barrier',)) < calls.index(('sync',)) < calls.index(('diagnostic_D2H',))
                < calls.index(('serialized_RAM_standin',)), 'Original final sync before diagnostic CPU transfer/publication')
        metadata = json.loads(RAMPath.files['/RAM/diagnostic/rank4.first-local.json'])
        require(len(metadata['tensors']) == 40 and not metadata['productive_CPU_staging']
                and not any(metadata[k] for k in ('numerical_qualified', 'fit_qualified', 'performance_qualified')),
                'Diagnostic metadata does not promote qualification')
        capture.restore()
        require(Module.forward is original_forward and all(not m.lora_A.hooks and not m.base_layer.hooks
                and not m.lora_B.hooks for m in modules.values()) and all(not v.hooks for v in witnessed),
                'Exact class/forward/tensor hook restoration')
        # A failed observer scope must restore phase and retain failure clones for cleanup.
        failed = observer.Capture('control', plan, '/RAM/failure', batch['per_rank'][4])
        failed.torch, failed.runtime = torch, NS(rank=4, device=device, completed_updates=0, done=False)
        failed.module_names = {id(modules[first_name]): first_name}; failed.chunks = {first_name: []}
        failed.marker_value = (1, 0, batch['sha256'], 'a'*64, batch['global_target_tokens'])
        failed.phases = ['forward', 'backward']
        def broken():
            with failed.phase('forward'):
                with failed.chunk(modules[first_name], 0, Tensor((1, 1024, 5376), device, calls)):
                    raise ValueError('Injected native failure')
        rejected(broken)
        require(failed.context is None and failed.phase_value is None and failed.values and failed.events,
                'Failure restores contexts and retains clones/events')
        wrong = observer.Capture('candidate', plan, '/RAM/wrong', batch['per_rank'][4])
        rejected(lambda: wrong.install(policy, runtime))
        result = dict(components=40, actual_source_shape_clone_bytes=metadata['captured_tensor_bytes'],
            serialization_scope='RAM metadata stand-in; no safetensors format, bytes, finite or numerical result claimed',
            warm_and_native_checkpoint_replay_controls=True, unchanged_gradient_return=True,
            wrong_example_rank_and_duplicate_rejected=True, failed_clones_retained=True)
    finally:
        observer.Path = old_path
        if capture.forward_class is not None and Module.forward is capture.installed_forward: capture.restore()
        for key, value in inserted.items():
            require(sys.modules.get(key) is value, 'Own exact RAM module collaborator'); del sys.modules[key]
    return result

def check():
    began = time.monotonic()
    prepare = load(HERE/(PREFIX+'prepare-v1.py'), 'first_local_prepare')
    worker = load(HERE/(PREFIX+'worker-v1.py'), 'first_local_worker')
    observer = load(HERE/(PREFIX+'observer-v1.py'), 'first_local_observer')
    prep = prepare.build()
    require(worker._inverse == worker._original, 'Whole repaired worker inverse')
    controls = observer_controls(observer, prep)
    arms = {}
    for arm, rank in [('control', 4), ('candidate', 5)]:
        os.environ['LOCAL_RANK'] = str(rank)
        base = worker.provider(prep, arm); plan = json.loads(read(prep['arms'][arm]['AP']['path']))
        route = worker.build_route(arm, plan, plan, base, HERE/(PREFIX+'NO_ACTUAL_OUTPUT'), prep)
        require(route.numerical_capture.selected and route.numerical_capture.target['input_tokens'] == 1627,
                'Actual factory selects original example4 for both arms')
        old = load(HERE/'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-worker-v1.py', 'exact_old_factory_'+arm)
        old_route = old.build_route(arm, plan, plan, base, HERE/(PREFIX+'NO_ACTUAL_OUTPUT'), prep)
        raw = read(plan['selected_worker_snapshot']).decode()
        old_tensor = old_route.namespace['training_source'](raw, 'candidate')
        tensor = route.namespace['training_source'](raw, 'candidate')
        require(tensor == observer.phase_source(old_tensor), 'Whole original endpoint tensor inverse: two phase contexts only')
        require(tensor.index('_sustained_complete(repetition, row)') < tensor.index('_numerical_capture.export('),
                'Original Adam endpoint before diagnostic export')
        require(route.numerical_endpoint_sources == old_route.numerical_endpoint_sources,
                'Warm/reset/one-Adam complete/account/API bodies unchanged')
        for name, target, source in [
            ('raw_outer_source', 'globals_', inspect.getsource(route.route.worker.original.run)),
            ('route_main_source', 'namespace', inspect.getsource(route.route.worker.original.load_prior().main))]:
            compiled = route.namespace[name](source)
            require(target+'.update(_numerical_capture=_numerical_capture)' in compiled,
                    'Both actual compiler callback namespaces bind exact observer')
            if arm == 'candidate': require(all(k in compiled for k in ('_placement_route', '_gate_up_cache_marker', '_gate_up_cache_terminal')),
                    'Original placement/cache callback sets preserved')
        require(route.namespace['__file__'] == str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace,
                'Actual current worker and deep lease compiler globals')
        controller = load(HERE/(PREFIX+'controller-v1.py'), 'first_local_controller_'+arm)
        cref = prep['arms'][arm]['controller']; native_controller = controller.load(cref['path'], 'first_local_native_controller_'+arm)
        _, source = controller.compose(arm, plan, plan, native_controller, worker)
        require('first-local.json' in source['controller'] and 'pre-reduction.safetensors' not in source['controller'],
                'Actual rendered controller requires only selected observer artifacts')
        require(controller._inverse == controller._original, 'Whole original one-update controller inverse')
        arms[arm] = dict(rank=rank, tensor_sha256=hashlib.sha256(tensor.encode()).hexdigest(),
            callbacks_and_endpoint_unchanged=True)
    for suffix in ('worker-v1.py', 'controller-v1.py', 'assemble-v1.py'):
        argv = sys.argv
        try:
            sys.argv = [str(HERE/(PREFIX+suffix))]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(compile(read(HERE/(PREFIX+suffix)), str(HERE/(PREFIX+suffix)), 'exec'),
                     {'__file__': str(HERE/(PREFIX+suffix)), '__name__': '__main__'})
            require(json.loads(output.getvalue())['default_off'] is True, 'Physical defaultoff before provider/GPU action')
        finally: sys.argv = argv
    require(not set(sys.modules)&{'torch', 'triton', 'numpy', 'safetensors'}, 'No actual framework imports')
    return dict(schema='sft31_first_local_observer_source_proof_v1', source_review_passed=True,
        gates=['Whole repaired endpoint and controller source inverse',
            'Actual native BF16 LoRA/checkpoint chunk body and hook order RAM',
            'Warm zero/original once/backward replay zero/gradient unchanged',
            'Source example/rank/storage/clone cap and failure retention',
            'Terminal Adam/final barrier/sync/diagnostic publication/restore RAM',
            'Actual both-arm factory and two compiler namespaces/current lease globals',
            'Physical worker/controller/helper defaultoff'],
        arms=arms, observer_controls=controls, source_metadata_bytes_read=source_bytes,
        elapsed_seconds=time.monotonic()-began, RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_payload_bytes_read=0, actual_GPU_calls=0, actual_framework_imports=0,
        all_qualification_held=True, actual_hook_and_checkpoint_and_export_validation_held=True,
        unchanged_controls_reused='Frozen successful endpoint recovery native MRO/warm/reset/Adam1/count/cache/packing/controller/authority proofs; no broad repeated fixtures')

def main():
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s source cap'))); signal.alarm(120)
    sys.dont_write_bytecode = True; sys.pycache_prefix = '/tmp/first-local-source-only-20261011'
    original_data = importlib.machinery.SourceFileLoader.get_data
    def source_data(loader, path):
        if str(path).startswith(str(HERE)):
            require(str(path).endswith('.py'), 'Mapped sibling source only'); return read(path)
        return original_data(loader, path)
    importlib.machinery.SourceFileLoader.get_data = source_data
    Path.read_bytes = lambda path: read(path) if str(path).startswith(str(ROOT)) else READ(path)
    original_text = Path.read_text
    Path.read_text = lambda path, *a, **kw: read(path).decode() if str(path).startswith(str(ROOT)) else original_text(path, *a, **kw)
    allowed = {str(HERE/(PREFIX+'source-proof-v1.json')), str(HERE/(PREFIX+'source-harness-failure-v4.json'))}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path, mode = os.fsdecode(args[0]), args[1]
            if isinstance(mode, str) and any(c in mode for c in 'wax+'):
                require(path in allowed, 'Proof writes only own declared receipt')
            elif path.startswith(str(ROOT)):
                require(Path(path).suffix in ('.py', '.json', '.md'), 'No tensor/archive/header/library reads')
    sys.addaudithook(audit)
    try: result = check()
    except BaseException as error:
        with open(HERE/(PREFIX+'source-harness-failure-v4.json'), 'x') as handle:
            json.dump(dict(type=type(error).__name__, message=str(error), actual_payload_bytes_read=0), handle, indent=2)
        raise
    with open(HERE/(PREFIX+'source-proof-v1.json'), 'x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False); handle.write('\n')
    signal.alarm(0); print(json.dumps(result))

if __name__ == '__main__': main()
