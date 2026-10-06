"""CPU-only execution of the new queue and caller using the existing fake CUDA fixture."""
import ast
from contextlib import contextmanager
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import test_V8_four_stream_component_v1 as previous
import BASE_shared_host_MLP_eight_stream_attention_caller_v1 as caller

LEAF = LAB / 'adapters/gemma_V8_eight_stable_streams_component_v1.py'


def fake_leaf(*, fail_call=None, fail_fence=None, fail_event=None, fail_copy=None):
    with patch.object(previous, 'LEAF', LEAF):
        namespace, events, state, tensor, context = previous.fake_leaf(fail_call, fail_fence)
    event = namespace['torch'].cuda.Event
    references = inspect.getclosurevars(event.synchronize).nonlocals['references']
    synchronize = event.synchronize
    copy = tensor.copy_
    fence = namespace['torch'].cuda.Stream.synchronize
    failed = fail_event if fail_event is not None else fail_copy
    checked_fences = []

    def wait(self):
        synchronize(self)
        if self.call == fail_event:
            raise RuntimeError('injected event failure')

    def copy_to_cpu(self, other):
        if other.call == fail_copy:
            raise RuntimeError('injected CPU copy failure')
        return copy(self, other)

    def fence_stream(self):
        # The outer scope fences again after backward has unwound. The packet
        # must remain live throughout the first complete set of fence attempts.
        if failed is not None and len(checked_fences) < 8:
            assert all(ref() is not None for ref in references[failed]), 'Failed drain packet released before fencing'
            checked_fences.append(self.cuda_stream)
        return fence(self)

    event.synchronize = wait
    tensor.copy_ = copy_to_cpu
    namespace['torch'].cuda.Stream.synchronize = fence_stream
    return namespace, events, state, tensor, context, checked_fences


def forward(namespace, tensor, kv=4, dimension=512, window=None, length=8767):
    inputs = (tensor('Q', (1, 32, length, dimension)),
              tensor('K', (1, kv, length, dimension)), tensor('V', (1, kv, length, dimension)))
    return namespace['tiled_attention_forward'](SimpleNamespace(sliding_window=window), *inputs, None)


class EightStreamChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(caller._ACTIVE)

    def test_eight_submits_original_traversal_before_first_ordered_drain(self):
        for kv, dim, window in ((4, 512, None), (16, 256, 1024)):
            ns, events, state, _, context, _ = fake_leaf()
            with ns['stream_scope'](0):
                ctx, dy = context(kv, dim, window)
                ns['_EightStreamBackward'].backward(ctx, dy)
                row = ns['backward_readout']()
                self.assertEqual((row['calls'], row['drained_calls'], row['max_pending_calls']), (72, 72, 8))
                self.assertEqual(row['mode'], 'eight_stable_streams_original_inner_calls')
                self.assertEqual((row['original_head_chunk'], row['original_query_chunk']), (4, 1024))
            ordered = [row for row in events if row[0] in ('submit', 'ready', 'drain')]
            self.assertEqual(ordered[:9], [('submit', i, i + 1) for i in range(8)] + [('ready', 0, 1)])
            self.assertEqual([(r[1], r[2]) for r in ordered if r[0] == 'drain'],
                             [(i, name) for i in range(72) for name in ('Q', 'K', 'V')])
            self.assertEqual([r[2] for r in ordered if r[0] == 'submit'], [1 + i % 8 for i in range(72)])
            self.assertEqual(len([r for r in events if r[0] == 'wait_producer']), 8)
            self.assertEqual(len([r for r in events if r[0] == 'record_input']), 32)
            self.assertTrue(state.returned)

    def test_stable_handles_scope_reuse_and_all_fences(self):
        ns, events, _, _, context, _ = fake_leaf()
        with ns['stream_scope'](0):
            for length in (33, 8767):
                ctx, dy = context(4, 512, None, length)
                ns['_EightStreamBackward'].backward(ctx, dy)
            with self.assertRaises(RuntimeError):
                with ns['stream_scope'](0): pass
        row = ns['scope_readout']()
        self.assertEqual((row['inner_calls'], row['drained_calls']), (80, 80))
        self.assertEqual(row['stream_handles'], list(range(1, 9)))
        self.assertEqual(row['fenced_streams'], [True] * 8)
        self.assertTrue(row['all_streams_fenced'] and row['closed'] and row['state_cleared'])
        self.assertIsNone(ns['_streams'])
        self.assertEqual(len([r for r in events if r[0] == 'new_stream']), 8)
        row['fenced_streams'][0] = False
        self.assertEqual(ns['scope_readout']()['fenced_streams'], [True] * 8)

    def test_event_and_copy_failure_retain_packet_until_every_fence(self):
        for failure in ({'fail_event': 0}, {'fail_copy': 0}):
            ns, events, _, _, context, fences = fake_leaf(**failure)
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                with ns['stream_scope'](0):
                    ctx, dy = context(4, 512, None)
                    ns['_EightStreamBackward'].backward(ctx, dy)
            self.assertEqual(fences, list(reversed(range(1, 9))))
            self.assertEqual([r[1] for r in events if r[0] == 'fence_stream'], list(reversed(range(1, 9))) * 2)
            self.assertIsNone(ns['_streams'])

    def test_inner_failure_and_one_failed_fence_attempt_all_streams(self):
        ns, events, _, _, context, _ = fake_leaf(fail_call=6)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with ns['stream_scope'](0):
                ctx, dy = context(4, 512, None); ns['_EightStreamBackward'].backward(ctx, dy)
        self.assertEqual([r[1] for r in events if r[0] == 'fence_stream'], list(reversed(range(1, 9))) * 2)
        ns, events, _, _, _, _ = fake_leaf(fail_fence=2)
        with self.assertRaisesRegex(RuntimeError, 'synchronization failure'):
            with ns['stream_scope'](0): pass
        self.assertEqual([r[1] for r in events if r[0] == 'fence_stream'], list(reversed(range(1, 9))))
        row = ns['scope_readout']()
        self.assertFalse(row['all_streams_fenced'])
        self.assertEqual(row['fenced_streams'], [True, False, True, True, True, True, True, True])
        self.assertTrue(row['closed'] and row['state_cleared'])

    def test_default_off_and_long_or_unsupported_fallback_have_no_tensor_work(self):
        ns, events, _, tensor, _, _ = fake_leaf()
        self.assertEqual(forward(ns, tensor), ('original_fallback', None))
        self.assertEqual(events, [])
        with ns['stream_scope'](0):
            for length in (8768, 32768):
                self.assertEqual(forward(ns, tensor, length=length), ('original_fallback', None))
            self.assertEqual(forward(ns, tensor, dimension=256), ('original_fallback', None))
            self.assertEqual(forward(ns, tensor), ('eligible_original_forward', None))
        self.assertFalse(any(r[0] in ('submit', 'drain', 'record_input') for r in events))
        self.assertEqual(ns['scope_readout']()['fallback_lengths'], {'8768': 1, '32768': 1, '8767': 1})
        with caller.attention_scope(None, 0) as row:
            self.assertFalse(row['enabled'])

    def test_caller_restores_all61_and_requires_own_actual_eight_proof(self):
        config = lambda: SimpleNamespace(_attn_implementation=caller.ORIGINAL)
        policy = SimpleNamespace(config=config(), text_model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(config=config())) for _ in range(60)]))
        with self.assertRaises(RuntimeError):
            with caller.attention_scope(policy, 0, enabled=True, qualification={'both_actual_components_qualified': True}): pass
        ns, _, _, tensor, context, _ = fake_leaf()
        ns['register_training_backend'] = lambda: ns['NAME']
        with patch.dict(sys.modules, {ns['NAME']: SimpleNamespace(**ns)}):
            with caller.attention_scope(policy, 0, enabled=True,
                    qualification={'both_actual_eight_stream_components_qualified': True}) as row:
                with self.assertRaises(RuntimeError): caller.require_closed()
                forward(ns, tensor)
                ctx, dy = context(4, 512, None); ns['_EightStreamBackward'].backward(ctx, dy)
            self.assertTrue(row['all61_original_configs_restored'])
            self.assertEqual(row['scope_statistics']['max_pending_calls'], 8)
        self.assertTrue(all(c._attn_implementation == caller.ORIGINAL for c in
                            [policy.config, *[l.self_attn.config for l in policy.text_model.layers]]))

    def test_actual_caller_predicate_refuses_four_pending_metadata(self):
        config = lambda: SimpleNamespace(_attn_implementation=caller.ORIGINAL)
        policy = SimpleNamespace(config=config(), text_model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(config=config())) for _ in range(60)]))
        @contextmanager
        def scope(device): yield
        row = {'closed': True, 'state_cleared': True, 'all_streams_fenced': True,
            'fenced_streams': [True] * 8, 'stream_handles': list(range(8)),
            'eligible_backwards': 1, 'eligible_forwards': 1, 'inner_calls': 72,
            'drained_calls': 72, 'max_pending_calls': 4}
        fake = SimpleNamespace(register_training_backend=lambda: caller.BACKEND, stream_scope=scope,
                               scope_readout=lambda: row)
        with patch.dict(sys.modules, {caller.BACKEND: fake}):
            with self.assertRaisesRegex(RuntimeError, 'fully drain'):
                with caller.attention_scope(policy, 0, enabled=True,
                    qualification={'both_actual_eight_stream_components_qualified': True}): pass
        self.assertEqual(policy.config._attn_implementation, caller.ORIGINAL)

    def test_unchanged_original_math_traversal_and_return_AST(self):
        original = ast.parse((LAB / 'adapters/gemma_tiled_efficient_training_v8.py').read_text())
        candidate = ast.parse(LEAF.read_text())
        first = next(n for n in ast.walk(original) if isinstance(n, ast.FunctionDef) and n.name == 'backward')
        second = next(n for n in ast.walk(candidate) if isinstance(n, ast.FunctionDef) and n.name == 'backward')
        for name in ('q', 'k', 'v', 'output', 'gradients', 'groups', 'kv_chunk', 'q_stop', 'k_start', 'head_end'):
            def assignment(tree):
                return next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
            self.assertEqual(ast.dump(assignment(first)), ast.dump(assignment(second)), name)
        for target in ('start', 'head', 'q_start'):
            def traversal(tree):
                return next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                            and isinstance(n.target, ast.Name) and n.target.id == target).iter
            self.assertEqual(ast.dump(traversal(first)), ast.dump(traversal(second)))
        drains = lambda tree: [ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr in ('copy_', 'add_')]
        self.assertEqual(drains(first), drains(second))
        self.assertEqual(ast.dump(first.body[-1]), ast.dump(second.body[-1]))


if __name__ == '__main__': unittest.main()
