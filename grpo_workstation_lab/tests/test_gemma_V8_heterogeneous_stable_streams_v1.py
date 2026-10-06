"""Stdlib-only selector fixtures; no Torch, tensors, GPU or live admission."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'adapters/gemma_V8_heterogeneous_stable_streams_v1.py'


def load():
    spec = importlib.util.spec_from_file_location('heterogeneous_fixture', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policy(module, aliases=False):
    configs = [SimpleNamespace(_attn_implementation=module.ORIGINAL) for _ in range(61)]
    if aliases:
        configs[1] = configs[0]
    return SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(config=c)) for c in configs[1:]])), configs


def arguments(module, rank):
    sha = 'a' * 64
    return {'enabled': True, 'maximum_sequence_length': 8534,
        'manifest': {'resource_request': {'physical_gpu_indices': list(range(6)), 'gpu_uuids': list(module.UUIDS)}},
        'admission': {'root_authorized_once': True, 'all_selected_GPUs_released_before_launch': True, 'manifest_sha256': sha},
        'admitted_identity': {'rank': rank, 'physical_index': rank, 'manifest_sha256': sha,
            'GPU_uuid': module.UUIDS[rank], 'GPU_name': 'NVIDIA GeForce RTX ' + ('5090' if rank in (0, 1, 5) else '4090'),
            'pci_bus_id': module.BUSES[rank]},
        'qualification': {'both_actual_eight_and_thirtytwo_stream_components_qualified': True,
            'eight_component_closed_sha256': module.EIGHT_CLOSED_SHA,
            'thirtytwo_component_closed_sha256': module.THIRTYTWO_CLOSED_SHA}}


class Leaf:
    def __init__(self, name, count, failed_fence=None):
        self.name, self.count, self.failed_fence = name, count, failed_fence
        self.events = []
        self.stats = {'closed': False, 'state_cleared': False, 'all_streams_fenced': False,
            'fenced_streams': [False] * count, 'stream_handles': list(range(count)),
            'eligible_forwards': 0, 'eligible_backwards': 0, 'inner_calls': 0, 'drained_calls': 0, 'max_pending_calls': 0}

    def register_training_backend(self):
        self.events.append('register')
        return self.name

    @contextmanager
    def stream_scope(self, device):
        self.events.append(('scope', device))
        try:
            yield
        finally:
            for i in range(self.count):
                self.events.append(('fence', i))
                self.stats['fenced_streams'][i] = i != self.failed_fence
            self.stats.update(closed=True, state_cleared=True,
                all_streams_fenced=all(self.stats['fenced_streams']))

    def forward(self, value):
        self.events.append(('forward', value))
        self.stats['eligible_forwards'] += 1
        return value

    def backward(self, cotangent):
        self.events.append(('backward', cotangent))
        self.stats.update(eligible_backwards=self.stats['eligible_backwards'] + 1,
            inner_calls=self.count, drained_calls=self.count, max_pending_calls=self.count)
        return cotangent

    def scope_readout(self):
        return self.stats.copy()


class SelectorChecks(unittest.TestCase):
    def test_import_and_default_long_paths_never_import_Torch_backend(self):
        code = "import runpy,sys; runpy.run_path(sys.argv[1]); assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, '-B', '-c', code, str(SOURCE)], check=True)
        module = load()
        for kwargs in ({}, {'enabled': True, 'maximum_sequence_length': 8768},
                       {'enabled': True, 'maximum_sequence_length': 32768}):
            with self.subTest(kwargs=kwargs), patch.object(module, 'import_module', side_effect=AssertionError('fast import')):
                with module.attention_scope(None, None, **kwargs) as state:
                    self.assertFalse(state['enabled'])
                module.require_closed()

    def test_all_six_route_original_mock_FW_BW_and_fence_exact_count(self):
        for rank in range(6):
            with self.subTest(rank=rank):
                module = load(); p, configs = policy(module, aliases=True)
                count = 32 if rank in (0, 1, 5) else 8
                leaf = Leaf(module.BACKENDS[count], count)
                with patch.object(module, 'import_module', return_value=leaf) as imported:
                    with module.attention_scope(p, 'actual-device', **arguments(module, rank)) as state:
                        self.assertTrue(all(c._attn_implementation == leaf.name for c in configs))
                        self.assertIs(leaf.forward(p), p)
                        self.assertIs(leaf.backward(p), p)
                        with self.assertRaises(RuntimeError): module.require_closed()
                    imported.assert_called_once_with(leaf.name)
                self.assertEqual(state['selected_stream_count'], count)
                self.assertTrue(state['all61_original_configs_restored'])
                self.assertTrue(all(c._attn_implementation == module.ORIGINAL for c in configs))
                self.assertEqual([event for event in leaf.events if isinstance(event, tuple) and event[0] == 'fence'],
                    [('fence', i) for i in range(count)])
                module.require_closed()

    def test_unknown_or_mismatched_admission_refuses_before_import(self):
        mutations = [('physical_index', 6), ('physical_index', True), ('rank', 1), ('rank', False),
            ('GPU_uuid', 'GPU-unknown'), ('GPU_name', 'NVIDIA GeForce RTX 4090'),
            ('pci_bus_id', '00000000:E1:00.0'), ('manifest_sha256', 'b' * 64)]
        for field, value in mutations:
            module = load(); p, _ = policy(module); args = arguments(module, 0)
            args['admitted_identity'][field] = value
            with self.subTest(field=field), patch.object(module, 'import_module', side_effect=AssertionError('fast import')):
                with self.assertRaises(RuntimeError), module.attention_scope(p, None, **args): pass
        for location, key, value in [('admission', 'root_authorized_once', False),
                ('qualification', 'thirtytwo_component_closed_sha256', '0' * 64)]:
            module = load(); p, _ = policy(module); args = arguments(module, 0); args[location][key] = value
            with self.subTest(key=key), patch.object(module, 'import_module', side_effect=AssertionError('fast import')):
                with self.assertRaises(RuntimeError), module.attention_scope(p, None, **args): pass

    def test_body_exception_restores_configs_attempts_all_fences_blocks_Step(self):
        module = load(); p, configs = policy(module); leaf = Leaf(module.BACKENDS[32], 32)
        with patch.object(module, 'import_module', return_value=leaf):
            with self.assertRaisesRegex(ValueError, 'original body'), module.attention_scope(p, None, **arguments(module, 0)) as state:
                leaf.forward(p); leaf.backward(p)
                raise ValueError('original body')
        self.assertTrue(all(c._attn_implementation == module.ORIGINAL for c in configs))
        self.assertEqual(len([e for e in leaf.events if isinstance(e, tuple) and e[0] == 'fence']), 32)
        self.assertTrue(state['scope_statistics']['all_streams_fenced'])
        with self.assertRaises(RuntimeError): module.require_closed()

    def test_failed_fence_or_unused_scope_blocks_Step(self):
        for failure in ('fence', 'unused'):
            module = load(); p, configs = policy(module)
            leaf = Leaf(module.BACKENDS[8], 8, failed_fence=3 if failure == 'fence' else None)
            with self.subTest(failure=failure), patch.object(module, 'import_module', return_value=leaf):
                with self.assertRaises(RuntimeError), module.attention_scope(p, None, **arguments(module, 2)):
                    if failure != 'unused': leaf.forward(p); leaf.backward(p)
            self.assertTrue(all(c._attn_implementation == module.ORIGINAL for c in configs))
            self.assertEqual(len([e for e in leaf.events if isinstance(e, tuple) and e[0] == 'fence']), 8)
            with self.assertRaises(RuntimeError): module.require_closed()

    def test_nested_and_wrong_config_refuse(self):
        module = load(); p, configs = policy(module); leaf = Leaf(module.BACKENDS[8], 8)
        with patch.object(module, 'import_module', return_value=leaf):
            with module.attention_scope(p, None, **arguments(module, 2)):
                with self.assertRaises(RuntimeError), module.attention_scope(p, None, **arguments(module, 2)): pass
                with self.assertRaises(RuntimeError), module.attention_scope(None, None, enabled=True, maximum_sequence_length=32768): pass
                leaf.forward(p); leaf.backward(p)
        configs[3]._attn_implementation = 'foreign'
        with patch.object(module, 'import_module', side_effect=AssertionError('fast import')):
            with self.assertRaises(RuntimeError), module.attention_scope(p, None, **arguments(module, 2)): pass


if __name__ == '__main__':
    unittest.main()
