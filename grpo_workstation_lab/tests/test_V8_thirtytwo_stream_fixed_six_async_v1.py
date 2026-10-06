"""Bounded CPU-only queue32, original arithmetic, entry and metadata gates."""
import ast
import builtins
from contextlib import redirect_stdout
import inspect
import io
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import V8_thirtytwo_stream_fixed_six_async_v1 as candidate
import test_V8_four_stream_component_v1 as previous
import test_V8_eight_stream_fixed_six_calibration_v1 as helpers
import test_V8_eight_stream_fixed_six_calibration_v3 as entry_checks

LEAF = LAB / 'adapters/gemma_V8_thirtytwo_stable_streams_component_v1.py'


def fake_leaf(**failures):
    # Execute the preserved eight failure/lifetime helper with only its fence
    # count changed. The underlying fake CUDA fixture executes our actual leaf.
    source = ast.parse((LAB / 'tests/test_V8_eight_stream_component_v1.py').read_text())
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'fake_leaf')
    changes = 0
    for node in ast.walk(function):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 8:
            node.value = 32; changes += 1
    assert changes == 1
    namespace = {'previous': previous, 'LEAF': LEAF, 'inspect': inspect, 'patch': patch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), __file__, 'exec'), namespace)
    return namespace['fake_leaf'](**failures)


class Checks(unittest.TestCase):
    def test_inverse_leaf_AST_only_five_stream_counts_and_labels(self):
        before = ast.parse(LEAF.with_name('gemma_V8_eight_stable_streams_component_v1.py').read_text())
        after = ast.parse(LEAF.read_text())
        left, right = list(ast.walk(before)), list(ast.walk(after))
        self.assertEqual(len(left), len(right))
        counts = 0
        def label(value):
            for old, new in (('gemma_V8_eight_stable_streams_component_v1', 'gemma_V8_thirtytwo_stable_streams_component_v1'),
                    ('_EightStreamBackward', '_ThirtytwoStreamBackward'),
                    ('eight_stable_streams_original_inner_calls', 'thirtytwo_stable_streams_original_inner_calls'),
                    ('eight stable streams', '32 stable streams'), ('retains eight streams', 'retains 32 streams'),
                    ('Eight-stream scopes', '32-stream scopes'), ('Caller eight-stream scope', 'Caller 32-stream scope'),
                    ('all eight streams', 'all 32 streams')):
                value = value.replace(old, new)
            return value
        for old, new in zip(left, right):
            self.assertIs(type(old), type(new))
            for name, value in ast.iter_fields(old):
                actual = getattr(new, name)
                if isinstance(value, (ast.AST, list)): continue
                if isinstance(value, str): value = label(value)
                elif type(value) is int and value == 8:
                    value = 32; counts += 1
                self.assertEqual(actual, value, (type(old).__name__, name))
        self.assertEqual(counts, 5)

    def test_queue32_traversal_FIFO_producer_record_and_stable_handles(self):
        for kv, dimension, window in ((4, 512, None), (16, 256, 1024)):
            ns, events, state, _, context, _ = fake_leaf()
            with ns['stream_scope'](0):
                ctx, dy = context(kv, dimension, window)
                ns['_ThirtytwoStreamBackward'].backward(ctx, dy)
                row = ns['backward_readout']()
                self.assertEqual((row['calls'], row['drained_calls'], row['max_pending_calls']), (72, 72, 32))
                self.assertEqual(row['mode'], 'thirtytwo_stable_streams_original_inner_calls')
                ordered = [event for event in events if event[0] in ('submit', 'ready', 'drain')]
                self.assertEqual(ordered[:33], [('submit', i, i + 1) for i in range(32)] + [('ready', 0, 1)])
                self.assertEqual([(r[1], r[2]) for r in ordered if r[0] == 'drain'],
                    [(i, name) for i in range(72) for name in ('Q', 'K', 'V')])
                self.assertEqual([r[2] for r in ordered if r[0] == 'submit'], [1 + i % 32 for i in range(72)])
                self.assertEqual(len([r for r in events if r[0] == 'wait_producer']), 32)
                self.assertEqual(len([r for r in events if r[0] == 'record_input']), 128)
                with self.assertRaises(RuntimeError):
                    with ns['stream_scope'](0): pass
            scope = ns['scope_readout']()
            self.assertEqual(scope['stream_handles'], list(range(1, 33)))
            self.assertEqual(scope['fenced_streams'], [True] * 32)
            self.assertTrue(scope['all_streams_fenced'] and scope['closed'] and scope['state_cleared'] and state.returned)

    def test_failure_packet_lifetime_all32_fences_and_default_long_fallback(self):
        for failure in ({'fail_event': 0}, {'fail_copy': 0}, {'fail_call': 30}):
            ns, events, _, _, context, fences = fake_leaf(**failure)
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                with ns['stream_scope'](0):
                    ctx, dy = context(4, 512, None); ns['_ThirtytwoStreamBackward'].backward(ctx, dy)
            self.assertEqual([r[1] for r in events if r[0] == 'fence_stream'], list(reversed(range(1, 33))) * 2)
            if 'fail_call' not in failure: self.assertEqual(fences, list(reversed(range(1, 33))))
            self.assertIsNone(ns['_streams'])
        ns, events, _, _, _, _ = fake_leaf(fail_fence=2)
        with self.assertRaisesRegex(RuntimeError, 'synchronization failure'):
            with ns['stream_scope'](0): pass
        self.assertEqual([r[1] for r in events if r[0] == 'fence_stream'], list(reversed(range(1, 33))))
        self.assertFalse(ns['scope_readout']()['all_streams_fenced'])
        self.assertIsNone(ns['_streams'])
        ns, events, _, tensor, _, _ = fake_leaf()
        def forward(length):
            return ns['tiled_attention_forward'](SimpleNamespace(sliding_window=None),
                tensor('Q', (1, 32, length, 512)), tensor('K', (1, 4, length, 512)),
                tensor('V', (1, 4, length, 512)), None)
        self.assertEqual(forward(8767), ('original_fallback', None)); self.assertEqual(events, [])
        with ns['stream_scope'](0):
            for length in (8768, 32768): self.assertEqual(forward(length), ('original_fallback', None))
        self.assertFalse(any(r[0] in ('submit', 'drain', 'record_input') for r in events))

    def test_worker_original_numeric_calls_32_profile_and_304_scope_ledger(self):
        tree = candidate.worker_tree()
        old = candidate.predecessor.worker_tree()
        for name in ('actual', 'hashes', 'saved', 'passed'):
            def first_assignment(source):
                return next(node for node in ast.walk(source) if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for target in node.targets for t in ast.walk(target)))
            self.assertEqual(ast.dump(first_assignment(old)), ast.dump(first_assignment(tree)), name)
        profiles = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'profiles' for t in node.targets))
        self.assertEqual(ast.unparse(profiles.value.generators[0].iter), '((thirtytwo, 32),)')
        text = ast.unparse(tree)
        self.assertIn('(8, 32, 8)', text)
        self.assertEqual(text.count("['scope']['inner_calls'] == 304"), 2)
        self.assertEqual(candidate.CONTRACT['old_capacity_gate_bytes'], 4 * candidate.GIB)
        self.assertEqual(candidate.CONTRACT['diagnostic_torch_reserved_bytes'], 12 * candidate.GIB)
        self.assertEqual(candidate.RESOURCE['physical_gpu_indices'], list(range(6)))
        self.assertEqual(candidate.RESOURCE['per_gpu_peak_vram_gib_estimate_by_index'], [13] * 6)
        keys = [item for value in candidate.profile_replay.__code__.co_consts
            for item in (value if isinstance(value, tuple) else (value,)) if isinstance(item, str)]
        self.assertIn('checks_against_eight_after', keys)
        self.assertNotIn('checks_against_four_after', keys)

    def test_effective_globals_actual_default_and_pre_Torch_alias_refusal(self):
        for name in ('memory_snapshot', 'execution_gate', 'child_command', 'wait_for_owner',
                'verify_physical_rank', 'pending_storage_observer', 'profile_replay', 'worker', 'main'):
            actual, old = getattr(candidate, name), getattr(candidate.predecessor, name)
            self.assertEqual(inspect.signature(actual), inspect.signature(old))
            self.assertIs(inspect.unwrap(actual).__globals__, vars(candidate))
        for value in vars(candidate).values():
            if inspect.isfunction(value):
                self.assertFalse(helpers.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), value.__name__)
        with patch('builtins.__import__', helpers.no_torch), redirect_stdout(io.StringIO()): result = candidate.main([])
        self.assertEqual(result['id'], 'V8THIRTYTWOSTREAMSIXASYNCV1')
        self.assertEqual(result['kind'], 'V8_thirtytwo_stream_fixed_six_async_CPU_plan_v1')
        output = candidate.ROOT / 'grpo_workstation_lab/experiments' / candidate.IDENT
        for env in ({}, {'PYTORCH_CUDA_ALLOC_CONF': candidate.ALLOC_CONF},
                {'PYTORCH_CUDA_ALLOC_CONF': candidate.ALLOC_CONF, 'PYTORCH_ALLOC_CONF': 'backend:native'}):
            with patch.dict(candidate.os.environ, env, clear=True), patch.object(Path, 'read_text', side_effect=AssertionError('before metadata')):
                with self.assertRaisesRegex(ValueError, 'aliases required before Torch'):
                    candidate.execution_gate(output, output / 'parent_owned_v1.json', output / 'manifest.json')
        self.assertNotIn('torch', sys.modules)

    def test_actual_main_execute_real_owner_gate_child_publish_without_Torch(self):
        tree = ast.parse(textwrap.dedent(inspect.getsource(
            entry_checks.Checks.test_actual_main_execute_real_gate_child_command_and_publish_without_torch)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_component_result_v3':
                node.value = 'V8_thirtytwo_stream_fixed_six_async_component_result_v1'
            elif isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == 'QAT_LAB_GPU_LEASE' for k in node.keys):
                for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
                    node.keys.append(ast.Constant(key)); node.values.append(ast.Constant(candidate.ALLOC_CONF))
        namespace = {**vars(entry_checks), 'v3': candidate}
        exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
        namespace[tree.body[0].name](self)

    def test_actual32_predicate_refuses_eight_mode_or_pending_metadata(self):
        readout = {'mode': 'thirtytwo_stable_streams_original_inner_calls', 'stream_count': 32,
            'calls': 72, 'drained_calls': 72, 'max_pending_calls': 32, 'original_CPU_add_order': True}
        scope = {'stream_handles': list(range(32)), 'inner_calls': 72, 'drained_calls': 72,
            'closed': True, 'state_cleared': True, 'all_streams_fenced': True, 'fenced_streams': [True] * 32}
        backend = SimpleNamespace(backward_readout=lambda: readout, scope_readout=lambda: scope)
        candidate.check_streams(backend, 32, 72, closed=True)
        for key, bad in (('mode', 'eight_stable_streams_original_inner_calls'), ('max_pending_calls', 8), ('stream_count', 8)):
            original = readout[key]; readout[key] = bad
            with self.assertRaises(ValueError): candidate.check_streams(backend, 32, 72, closed=True)
            readout[key] = original


if __name__ == '__main__':
    unittest.main()
