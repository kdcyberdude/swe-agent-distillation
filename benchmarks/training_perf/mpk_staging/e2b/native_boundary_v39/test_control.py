"""Source fidelity, allocation metadata and stop-before-second-model guards."""
import ast
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import gates
import observer
import run as driver

HERE = Path(__file__).resolve().parent
ORIGINAL = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_native_boundary_candidate_v37')


def function(path, name, cls=None):
    tree = ast.parse(path.read_text())
    body = tree.body if cls is None else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)


def fixtures():
    allocations = []
    class Tensor:
        device = 'CPU_metadata_fixture'
        def __init__(self, shape=(1,), dtype='bf16', **kwargs):
            self.shape = (shape,) if isinstance(shape, int) else shape; self.dtype = dtype
        def numel(self): return math.prod(self.shape)
        def element_size(self): return 2 if self.dtype == 'bf16' else 8
        def data_ptr(self): return id(self)
        def item(self): return 0
    def allocate(shape, *args, **kwargs):
        result = Tensor(shape, **kwargs); allocations.append(result); return result
    torch = types.ModuleType('torch'); torch.bfloat16 = 'bf16'; torch.int64 = 'i64'
    torch.empty = torch.zeros = torch.full = allocate
    class Cache:
        modules = []
        @classmethod
        def load_by_key_path(cls, *args): raise AssertionError('Native loader must never be invoked by this fixture')
    codecache = types.ModuleType('torch._inductor.codecache'); codecache.PyCodeCache = Cache
    graphs = types.ModuleType('vllm.compilation.cuda_graph'); graphs.CUDAGraphWrapper = types.SimpleNamespace(_all_instances=[])
    quant = type('UnquantizedLinearMethod', (), {})
    modules = []
    for layer in (0, 15):
        for role in ('gate_up_proj', 'down_proj'):
            modules.append((f'language_model.model.layers.{layer}.mlp.{role}', types.SimpleNamespace(quant_method=quant(), weight=Tensor())))
    model = types.SimpleNamespace(named_modules=lambda: modules, parameters=lambda: iter([Tensor()]))
    class Worker:
        loads = 0
        def load_model(self, **kwargs): self.loads += 1
        def get_model(self): return model
    return dict(torch=torch, codecache=codecache, graphs=graphs, Worker=Worker, allocations=allocations)


def fake_imports(fixture):
    return {'torch': fixture['torch'], 'torch._inductor.codecache': fixture['codecache'],
        'vllm.compilation.cuda_graph': fixture['graphs']}


def worker_class(fixture):
    tree = ast.parse((HERE / 'native_worker.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    scope = dict(Worker=fixture['Worker'], os=os, Path=Path, json=json)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), 'native_worker_CPU_class', 'exec'), scope)
    return scope['NativeBoundaryWorker']


class Tests(unittest.TestCase):
    def pair(self, root):
        second = dict(phase='allocation_only', label=driver.LABEL, output=str(root / 'allocation_only'),
            cap=512, source_sha256={'fixed.py': 'same'})
        first = dict(second, phase='none', output=str(root / 'none'), paired_spec='second.json', paired_spec_sha256='second-sha',
            source_sha256={'fixed.py': 'same', 'second.json': 'second-sha'})
        return first, second

    def test_allocation_prefix_and_native_sampling_math_prefix_are_unchanged(self):
        old = function(ORIGINAL / 'observer.py', '__init__', 'Capture')
        new = function(HERE / 'observer.py', '__init__', 'Capture')
        site = next(i for i,n in enumerate(old.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == 'self.original_load')
        self.assertEqual(ast.dump(ast.Module(body=old.body[:site],type_ignores=[])), ast.dump(ast.Module(body=new.body[:site],type_ignores=[])))
        self.assertEqual(ast.unparse(new.body[site]), 'if not install:\n    return')
        def prefix(path):
            body = next(n.body for n in function(path, 'worker').body if isinstance(n, ast.Try))
            end = next(i for i,n in enumerate(body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='compare_native_target')
            return ast.dump(ast.Module(body=body[:end+1],type_ignores=[]))
        self.assertEqual(prefix(ORIGINAL / 'run.py'), prefix(HERE / 'base.py'))
        self.assertEqual(ast.dump(function(ORIGINAL / 'gates.py','compare_native_target')), ast.dump(function(HERE / 'gates.py','compare_native_target')))

    def test_actual_constructor_allocates_original_25_buffers_without_installing_loader(self):
        f = fixtures(); worker = f['Worker']()
        inventory = [dict(sha256=f'{n:064x}') for n in range(8)]
        before = f['codecache'].PyCodeCache.load_by_key_path.__func__
        with patch.dict(sys.modules, fake_imports(f)):
            capture = observer.Capture(worker, inventory, install=False)
        self.assertEqual(len(f['allocations']), 25)
        self.assertEqual(sum(t.numel()*t.element_size() for t in f['allocations']), 116888)
        self.assertEqual(len(capture.rows), 6)
        self.assertFalse(hasattr(capture, 'original_load'))
        self.assertIs(f['codecache'].PyCodeCache.load_by_key_path.__func__, before)

    def test_no_observer_worker_allocates_nothing_and_invalid_phase_stops_before_load(self):
        f = fixtures(); cls = worker_class(f)
        with patch.dict(sys.modules, fake_imports(f)), patch.dict(os.environ, E2B_ALLOCATION_MODE='none'):
            worker = cls(); worker.load_model(); worker.boundary_arm()
            row = worker.allocation_identity()
            self.assertTrue(gates.validate_allocation(row, 'none'))
        self.assertFalse(f['allocations']); self.assertEqual(worker.loads, 1)
        with patch.dict(os.environ, E2B_ALLOCATION_MODE='full_observer'):
            worker = cls()
            with self.assertRaises(ValueError): worker.load_model()
            self.assertEqual(worker.loads, 0)

    def test_observation_activity_or_wrong_allocation_footprint_is_rejected(self):
        row = dict(mode='allocation_only',buffer_count=25,allocation_bytes=116888,copy_counts=[0]*6,
            loader_unchanged=True,native_hooked_modules=0,host_callbacks=0,graph_capture_seen=False)
        self.assertTrue(gates.validate_allocation(row,'allocation_only'))
        for change in (dict(buffer_count=24),dict(allocation_bytes=116880),dict(copy_counts=[1]*6),
            dict(loader_unchanged=False),dict(native_hooked_modules=1),dict(host_callbacks=1),dict(graph_capture_seen=True)):
            with self.subTest(change=change), self.assertRaises(ValueError): gates.validate_allocation(row | change,'allocation_only')

    def test_paired_configuration_and_source_drift_fail_before_models(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=self.pair(Path(directory)/'new'); driver.validate_pair(a,b)
            for changed in (dict(b,cap=511),dict(b,phase='none'),dict(b,source_sha256={'fixed.py':'changed'})):
                with self.assertRaises(ValueError): driver.validate_pair(a,changed)

    def test_first_model_failure_prevents_second_model_and_leaves_partial_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new';a,b=self.pair(root);calls=[]
            def fail(spec,*args):
                calls.append(spec['phase']);Path(spec['output']).mkdir(parents=True)
                raise ValueError('original335 mismatch')
            with patch.object(driver.base,'read_spec',return_value=b),patch.object(driver.base,'outer',side_effect=fail):
                with self.assertRaisesRegex(ValueError,'original335'):driver.outer(a,Path('first.json'),'first-sha')
            self.assertEqual(calls,['none']);self.assertFalse((root/'allocation_only').exists())
            self.assertEqual(json.loads((root/'failure.json').read_text())['completed_phases'],[])

    def test_false_first_completion_prevents_second_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new';a,b=self.pair(root);calls=[]
            def false_completion(spec,*args):
                calls.append(spec['phase']);p=Path(spec['output'])/'generation';p.mkdir(parents=True)
                (p/'completion.json').write_text(json.dumps(dict(native335_exact=False,responses=9,phase=spec['phase'],Mirage_executed=False)))
            with patch.object(driver.base,'read_spec',return_value=b),patch.object(driver.base,'outer',side_effect=false_completion):
                with self.assertRaises(ValueError):driver.outer(a,Path('first.json'),'first-sha')
            self.assertEqual(calls,['none'])

    def test_both_completed_controls_preserve_order_and_response_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new';a,b=self.pair(root);calls=[]
            def complete(spec,*args):
                calls.append(spec['phase']);p=Path(spec['output'])/'generation';p.mkdir(parents=True)
                (p/'completion.json').write_text(json.dumps(dict(native335_exact=True,responses=9,phase=spec['phase'],Mirage_executed=False)))
            with patch.object(driver.base,'read_spec',return_value=b),patch.object(driver.base,'outer',side_effect=complete):
                driver.outer(a,Path('first.json'),'first-sha')
            self.assertEqual(calls,['none','allocation_only'])
            self.assertEqual(json.loads((root/'completion.json').read_text())['responses'],18)


if __name__ == '__main__': unittest.main()
