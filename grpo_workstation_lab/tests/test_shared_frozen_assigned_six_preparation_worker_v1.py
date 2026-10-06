"""Tiny stdlib fixtures; no Torch import, FD actions or model payload reads."""
import ast
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
SOURCE = LAB / 'adapters/shared_frozen_assigned_six_preparation_worker_v1.py'
spec = importlib.util.spec_from_file_location('assigned_worker_fixture', SOURCE)
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
PLAN = json.loads(Path(worker.PLAN_REF['path']).read_text())
EXPECTED = {}
for ref in worker.EXPECTED_BUILD_RECEIPTS.values():
    EXPECTED.update(json.loads(Path(ref['path']).read_text())['raw_hashes']['tensor_sha256'])


class SymbolicTensor:
    def __init__(self, name, descriptor):
        self.name, self.digest = name, EXPECTED[name]
        self.dtype = descriptor['dtype']; self.shape = tuple(descriptor['shape'])
        self._stride = tuple(descriptor['stride']); self.device = SimpleNamespace(type='cpu')
    def stride(self): return self._stride
    def to(self, **kwargs): return self
    def cpu(self): return self
    def contiguous(self): return self
    def copy_(self, other): self.digest = other.digest


class SymbolicBacking:
    def __init__(self, selected): self.selected, self.written = selected, []
    def creator_view(self, name):
        if name not in self.selected['ranges']: raise ValueError('outside assignment')
        self.written.append(name)
        return SimpleNamespace(name=name, release=lambda: None)


def symbolic_provider():
    path = LAB / 'adapters/shared_frozen_native_provider_v1.py'
    tree = ast.parse(path.read_text())
    namespace = {'__file__': str(path), 'Path': Path, 'json': json,
        'torch': SimpleNamespace(bfloat16='bfloat16'), 'require': worker.require}
    for name in ('_copy_creator', 'build_dense_creator', 'build_prepared_creator'):
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.Module([node], []), str(path), 'exec'), namespace)
    calls = {'native': [], 'clear': 0}
    def prepared(spec, device):
        key = '|'.join(spec['group_stems']); calls['native'].append(key)
        return tuple(SymbolicTensor(key + '::' + suffix, PLAN['descriptors'][key + '::' + suffix])
            for suffix in ('q', 'scales'))
    def clear(): calls['clear'] += 1
    native = SimpleNamespace(BASE=worker.ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct',
        checkpoint_stat=lambda path: tuple(next(iter(PLAN['specs'].values()))['checkpoint_stat']),
        _native_prepared=prepared, clear_native_marlin_caches=clear)
    namespace.update(native=native, _checked_plan=lambda value: value,
        _tensor=lambda view, descriptor: SymbolicTensor(view.name, descriptor),
        _hash_tensor=lambda value: value.digest)
    return SimpleNamespace(**namespace), calls


class Tests(unittest.TestCase):
    def test_fixed_original_full_partition_and_offsets(self):
        selected = [worker.assignment(PLAN, rank) for rank in range(6)]
        names = [name for row in selected for name in row['ranges']]
        self.assertEqual(len(names), 890); self.assertEqual(len(set(names)), 890)
        self.assertEqual(set(names), set(PLAN['layout']))
        self.assertEqual([len(row['packed_group_keys']) for row in selected], [40] * 6)
        for rank, row in enumerate(selected):
            self.assertEqual(row['dense_names'], [name for name, value in PLAN['specs'].items()
                if value['layer'] in range(rank * 10, rank * 10 + 10)])
        for region in ('dense', 'packed'):
            entries = sorted((offset, offset + size) for name in names
                for kind, offset, size in [PLAN['layout'][name]] if kind == region)
            self.assertEqual(entries[0][0], 0); self.assertEqual(entries[-1][1], PLAN['lengths'][region])
            self.assertTrue(all(a[1] == b[0] for a, b in zip(entries, entries[1:])))
        changed = json.loads(json.dumps(PLAN)); first = selected[0]['dense_names'][:2]
        changed['layout'][first[1]] = changed['layout'][first[0]]
        with self.assertRaisesRegex(ValueError, 'overlap'): worker.assignment(changed, 0)

    def test_original_numeric_functions_execute_only_owned_names(self):
        provider, calls = symbolic_provider()
        selected = worker.assignment(PLAN, 4); backing = SymbolicBacking(selected)
        times = {'CPU_target_copy_ns': 0, 'hash_ns': 0}
        dense_fn, packed_fn = worker.creator_functions(provider, 4, times)
        stems = {spec['stem']: name for name, spec in PLAN['specs'].items()}
        class Reader:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get_tensor(self, key): return key
        def decompress(packed, scheme):
            name = stems[packed['weight_packed'].removesuffix('.weight_packed')]
            return {'weight': SymbolicTensor(name, PLAN['descriptors'][name])}
        modules = {
            'compressed_tensors.compressors.pack_quantized.base': SimpleNamespace(
                PackedQuantizationCompressor=SimpleNamespace(decompress=decompress)),
            'compressed_tensors.quantization': SimpleNamespace(QuantizationConfig=SimpleNamespace(
                model_validate=lambda value: SimpleNamespace(config_groups={'group_0': SimpleNamespace(
                    weights=SimpleNamespace(num_bits=4, group_size=32, symmetric=True))}))),
            'safetensors': SimpleNamespace(safe_open=lambda *args, **kwargs: Reader())}
        old_read = Path.read_text
        def read(path, *args, **kwargs):
            if path == provider.native.BASE / 'config.json': return '{"quantization_config": {}}'
            return old_read(path, *args, **kwargs)
        with patch.dict(sys.modules, modules), patch.object(Path, 'read_text', read):
            dense = dense_fn(backing, PLAN, provider.native.BASE)['tensor_sha256']
            packed = packed_fn(backing, PLAN, 'symbolic-device', {}, {})['tensor_sha256']
        expected = {name: EXPECTED[name] for name in selected['ranges']}
        worker.require_complete(selected, dense, packed, expected)
        self.assertEqual(backing.written, selected['dense_names'] + selected['packed_names'])
        self.assertEqual(calls['native'], selected['packed_group_keys'])
        self.assertEqual(calls['clear'], 42)
        self.assertGreater(times['CPU_target_copy_ns'], 0); self.assertGreater(times['hash_ns'], 0)
        del packed[next(iter(packed))]
        with self.assertRaisesRegex(ValueError, 'partial'): worker.require_complete(selected, dense, packed, expected)

    def test_wrong_owned_gate_and_environment_precede_torch(self):
        manifest = {'id': worker.IDENT, 'kind': 'ROOT_shared_frozen_assigned_six_preparation_manifest_v1',
            'shared_backing_plan': worker.PLAN_REF, 'expected_build_receipts': worker.EXPECTED_BUILD_RECEIPTS,
            'source_sha256': {str((LAB / 'orchestration' / (worker.GATE_MODULE + '.py')).relative_to(worker.ROOT)): 'digest',
                str(SOURCE.relative_to(worker.ROOT)): 'digest'}}
        selected = worker.assignment(PLAN, 2)
        bundle = {'manifest': manifest, 'assignment': selected, 'plan': PLAN}
        gate = SimpleNamespace(__file__=str(LAB / 'orchestration' / (worker.GATE_MODULE + '.py')),
            writer_gate=lambda path, rank: bundle)
        environment = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5',
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
            'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8',
            'PYTORCH_ALLOC_CONF': 'backend:cudaMallocAsync', 'PYTORCH_CUDA_ALLOC_CONF': 'backend:cudaMallocAsync'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'; path.write_text(json.dumps(manifest))
            with patch.object(worker, 'digest', return_value='digest'), \
                    patch.object(worker.importlib, 'import_module', return_value=gate), patch.dict(worker.os.environ, environment, clear=True):
                self.assertIs(worker.execution_gate(path, 2), bundle)
                def wrong_owner(path, rank): raise ValueError('actual wrong PID/start/UUID/source')
                gate.writer_gate = wrong_owner
                with self.assertRaisesRegex(ValueError, 'wrong PID'): worker.execution_gate(path, 2)
                gate.writer_gate = lambda path, rank: bundle
                with patch.dict(worker.os.environ, {'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '32'}):
                    with self.assertRaisesRegex(ValueError, 'environment'): worker.execution_gate(path, 2)
        self.assertNotIn('torch', sys.modules)

    def test_released_creator_owner_blocks_close_and_foreign_range_refused(self):
        class Buffer(bytearray):
            closed = False
            def close(self): self.closed = True
        creator = worker.BorrowedAssignedCreator.__new__(worker.BorrowedAssignedCreator)
        creator.plan = {'layout': {'own': ['dense', 0, 16]}}
        creator.selected = {'ranges': {'own': ['dense', 0, 16]}}
        creator._maps, creator._fds, creator._views = {'dense': Buffer(16)}, [], []
        with self.assertRaisesRegex(ValueError, 'assigned'): creator.creator_view('foreign')
        view = creator.creator_view('own'); view.release()
        with self.assertRaisesRegex(ValueError, 'owners'): creator.close()
        self.assertFalse(creator._maps['dense'].closed)
        del view; creator.close(); self.assertEqual(creator._maps, {})

    def test_branches_overlap_have_separate_owners_and_join_failures(self):
        selected = worker.assignment(PLAN, 1)
        packed_started, dense_done = threading.Event(), threading.Event()
        closed, mapped_regions, devices = [], [], []
        class Creator:
            def __init__(self, provider, plan, links, owner, own):
                self.region = {entry[0] for entry in own['ranges'].values()}
                mapped_regions.append(self.region)
            def close(self): closed.append(self.region)
        def dense(*args):
            self.assertTrue(packed_started.wait(1))
            dense_done.set(); return {'tensor_sha256': {}}
        def packed(*args):
            self.assertNotEqual(threading.get_ident(), main_thread)
            packed_started.set(); self.assertTrue(dense_done.wait(1))
            return {'tensor_sha256': {}}
        def device(value): devices.append(value); return nullcontext()
        native = SimpleNamespace(BASE='symbolic', cache_readout=lambda: {
            'CPU_projection_entries': 0, 'GPU_projection_entries': 0}, clear_native_marlin_caches=lambda: None)
        provider = SimpleNamespace(native=native)
        torch = SimpleNamespace(cuda=SimpleNamespace(device=device, synchronize=lambda value: None))
        main_thread = threading.get_ident()
        with patch.object(worker, 'BorrowedAssignedCreator', Creator), \
                patch.object(worker, 'creator_functions', return_value=(dense, packed)):
            result, clocks = worker.build_assigned_branches(provider, PLAN, {}, {}, selected, 'cuda:1', {}, torch)
        self.assertEqual(set(result), {'dense', 'packed'})
        self.assertEqual(sorted(map(sorted, mapped_regions)), [['dense'], ['packed']])
        self.assertEqual(len(closed), 2); self.assertEqual(devices, ['cuda:1'])
        self.assertLess(clocks['packed_start']['monotonic_ns'], clocks['dense_end']['monotonic_ns'])
        packed_started.clear(); dense_done.clear(); closed.clear()
        def failure(*args): packed_started.set(); raise ValueError('original native failed')
        with patch.object(worker, 'BorrowedAssignedCreator', Creator), \
                patch.object(worker, 'creator_functions', return_value=(dense, failure)):
            with self.assertRaisesRegex(ValueError, 'native failed'):
                worker.build_assigned_branches(provider, PLAN, {}, {}, selected, 'cuda:1', {}, torch)
        self.assertEqual(len(closed), 2)
        self.assertFalse(any(thread.name == 'assigned-packed-creator' for thread in threading.enumerate()))

    def test_default_and_argument_refusal_no_actions(self):
        result = subprocess.run([sys.executable, str(SOURCE)], capture_output=True, text=True, check=True)
        row = json.loads(result.stdout)
        self.assertFalse(row['Torch_imported']); self.assertEqual(row['GPU_runtime_actions'], 0)
        with patch.object(sys, 'argv', [str(SOURCE), '--execute']), patch.object(worker, 'worker') as run:
            with self.assertRaisesRegex(ValueError, 'manifest and rank'): worker.main()
            run.assert_not_called()


if __name__ == '__main__': unittest.main()
