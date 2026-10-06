"""Pure CPU queue/lifetime tests; fake CUDA objects never import a framework."""
import ast
import copy
from contextlib import contextmanager, nullcontext, ExitStack
import io
import json
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import test_V8_profile_namespace_v2 as owner_checks
with patch('builtins.__import__', side_effect=owner_checks.cpu_import):
    import V8_global8767_four_stream_component_v2 as global_probe
    import V8_local8767_four_stream_component_v2 as local_probe
    import launch_V8_global8767_four_stream_parent_v2 as global_parent
    import launch_V8_local8767_four_stream_parent_v2 as local_parent

LEAF = LAB / 'adapters/gemma_V8_four_stable_streams_component_v1.py'
PAIRS = ((global_probe, global_parent), (local_probe, local_parent))


def fake_leaf(fail_call=None, fail_fence=None):
    events, references = [], {}
    state = SimpleNamespace(current=99, call=0, returned=False, serial=0, fence_failed=False)
    class Tensor:
        def __init__(self, name, shape, call=None):
            self.name, self.shape, self.call = name, shape, call
            self.dtype = 'bf16'; self.device = SimpleNamespace(type='cuda')
        def __getitem__(self, indices):
            shape = tuple(len(range(size)[index]) if isinstance(index, slice) else 1
                          for size, index in zip(self.shape, indices))
            return Tensor(self.name, shape, self.call)
        def detach(self): return self
        def requires_grad_(self): return self
        def float(self): return self
        def transpose(self, *args): return self
        def record_stream(self, stream): events.append(('record_input', self.name, stream.cuda_stream))
        def cpu(self): return self
        def copy_(self, other): events.append(('drain', other.call, 'Q', state.current)); return self
        def add_(self, other): events.append(('drain', other.call, self.name, state.current)); return self
    class Stream:
        def __init__(self, device=None):
            state.serial += 1; self.cuda_stream = state.serial; events.append(('new_stream', self.cuda_stream))
        def wait_stream(self, producer): events.append(('wait_producer', self.cuda_stream, producer.cuda_stream))
        def synchronize(self):
            events.append(('fence_stream', self.cuda_stream))
            if self.cuda_stream == fail_fence and not state.fence_failed:
                state.fence_failed = True
                raise RuntimeError('injected one-stream synchronization failure')
    @contextmanager
    def selected(stream):
        previous = state.current; state.current = stream.cuda_stream
        try: yield
        finally: state.current = previous
    class Event:
        def record(self, stream):
            self.call = state.call - 1; self.stream = stream.cuda_stream
            events.append(('record_event', self.call, self.stream))
        def synchronize(self):
            assert all(ref() is not None for ref in references[self.call]), 'Pending leaves/output/gradients released early'
            events.append(('ready', self.call, self.stream))
    def attend(q, k, v, *args):
        return Tensor('O', (1, 1, 1, 1), state.call)
    def grad(output, leaves, dy):
        call = state.call; state.call += 1; events.append(('submit', call, state.current))
        if call == fail_call: raise RuntimeError('injected original inner-call failure')
        gradients = tuple(Tensor(name, leaf.shape, call) for name, leaf in zip(('Q', 'K', 'V'), leaves))
        references[call] = [weakref.ref(tensor) for tensor in (*leaves, output, *gradients)]
        return gradients
    def returned(*args):
        assert all(ref() is None for refs in references.values() for ref in refs), 'Pending tensors retained at original return boundary'
        state.returned = True; return (1, 2, 3)
    class OriginalBackward:
        forward = object()
        @staticmethod
        def apply(*args): return 'eligible_original_forward'
    original = SimpleNamespace(TrainingMask=object(), training_mask=object(), QUERY_CHUNK=1024,
        BACKWARD_QUERY_HEAD_CHUNK=4, kernel=SimpleNamespace(_attend=attend), _return_gradients=returned,
        _ReleasedInputsBackward=OriginalBackward, tiled_attention_forward=lambda *args, **kwargs: ('original_fallback', None))
    cuda = SimpleNamespace(Stream=Stream, Event=Event, stream=selected, current_stream=lambda device: SimpleNamespace(cuda_stream=99))
    torch = SimpleNamespace(cuda=cuda, bfloat16='bf16', float32='fp32', enable_grad=nullcontext,
        empty_like=lambda tensor, **kwargs: Tensor('Q', tensor.shape),
        zeros_like=lambda tensor, **kwargs: Tensor(tensor.name, tensor.shape), autograd=SimpleNamespace(grad=grad))
    namespace = {'torch': torch, 'original': original, 'contextmanager': contextmanager, 'ExitStack': ExitStack, 'once_differentiable': lambda f: f}
    tree = ast.parse(LEAF.read_text()); tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, str(LEAF), 'exec'), namespace)
    def context(kv, dimension, window, length=8767):
        # Saved inputs are unpacked fresh, as in the original pageable component.
        class Context:
            scaling = 1.0
            @property
            def saved_tensors(self):
                return (Tensor('Q', (1, 32, length, dimension)), Tensor('K', (1, kv, length, dimension)), Tensor('V', (1, kv, length, dimension)))
        ctx = Context(); ctx.window = window
        return ctx, Tensor('upstream', (1, length, 32, dimension))
    return namespace, events, state, Tensor, context


class StreamChecks(unittest.TestCase):
    def setUp(self):
        guard = patch('builtins.__import__', side_effect=owner_checks.cpu_import)
        guard.start(); self.addCleanup(guard.stop)

    def test_four_original_calls_dispatch_before_first_ordered_drain(self):
        for kv, dimension, window in ((4, 512, None), (16, 256, 1024)):
            namespace, events, state, _, context = fake_leaf()
            with namespace['stream_scope'](0):
                ctx, dy = context(kv, dimension, window)
                namespace['_FourStreamBackward'].backward(ctx, dy)
                readout = namespace['backward_readout']()
                self.assertEqual(readout['calls'], 72); self.assertEqual(readout['max_pending_calls'], 4)
            ordered = [row for row in events if row[0] in ('submit', 'ready', 'drain')]
            self.assertEqual(ordered[:5], [('submit', 0, 1), ('submit', 1, 2), ('submit', 2, 3), ('submit', 3, 4), ('ready', 0, 1)])
            self.assertEqual([(row[1], row[2]) for row in ordered if row[0] == 'drain'],
                [(i, name) for i in range(72) for name in ('Q', 'K', 'V')])
            self.assertEqual([row[2] for row in ordered if row[0] == 'submit'], [1 + i % 4 for i in range(72)])
            self.assertTrue(state.returned)
            self.assertEqual(len([row for row in events if row[0] == 'record_input']), 16)
            self.assertEqual(len([row for row in events if row[0] == 'wait_producer']), 4)

    def test_scope_aggregates_reuse_fence_clear_and_snapshots(self):
        namespace, events, _, _, context = fake_leaf()
        with namespace['stream_scope'](0):
            for _ in range(2):
                ctx, dy = context(4, 512, None); namespace['_FourStreamBackward'].backward(ctx, dy)
            with self.assertRaises(RuntimeError):
                with namespace['stream_scope'](0): pass
        scope = namespace['scope_readout']()
        self.assertEqual(scope['eligible_backwards'], 2); self.assertEqual(scope['inner_calls'], scope['drained_calls'])
        self.assertEqual(scope['inner_calls'], 144); self.assertEqual(scope['stream_handles'], [1, 2, 3, 4])
        self.assertTrue(scope['closed'] and scope['state_cleared'] and scope['all_streams_fenced'])
        self.assertIsNone(namespace['_streams'])
        self.assertEqual(len([row for row in events if row[0] == 'new_stream']), 4)
        scope['fenced_streams'][0] = False
        self.assertEqual(namespace['scope_readout']()['fenced_streams'], [True] * 4)

    def test_inner_failure_fences_all_four_before_scope_clear(self):
        namespace, events, _, _, context = fake_leaf(fail_call=1)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with namespace['stream_scope'](0):
                ctx, dy = context(4, 512, None); namespace['_FourStreamBackward'].backward(ctx, dy)
        self.assertEqual([row[1] for row in events if row[0] == 'fence_stream'], [4, 3, 2, 1, 4, 3, 2, 1])
        self.assertIsNone(namespace['_streams']); self.assertTrue(namespace['scope_readout']()['closed'])

    def test_one_fence_failure_still_fences_other_three_and_clears_state(self):
        namespace, events, _, _, _ = fake_leaf(fail_fence=2)
        with self.assertRaisesRegex(RuntimeError, 'one-stream synchronization'):
            with namespace['stream_scope'](0): pass
        self.assertEqual([row[1] for row in events if row[0] == 'fence_stream'], [4, 3, 2, 1])
        scope = namespace['scope_readout']()
        self.assertEqual(scope['fenced_streams'], [True, False, True, True])
        self.assertFalse(scope['all_streams_fenced'])
        self.assertTrue(scope['closed'] and scope['state_cleared'])
        self.assertIsNone(namespace['_streams'])

    def test_default_off_long_and_unsupported_fallback_create_no_tensor_work(self):
        namespace, events, _, Tensor, _ = fake_leaf()
        function = namespace['tiled_attention_forward']; module = SimpleNamespace(sliding_window=None)
        q, k, v = Tensor('Q', (1, 32, 8767, 512)), Tensor('K', (1, 4, 8767, 512)), Tensor('V', (1, 4, 8767, 512))
        self.assertEqual(function(module, q, k, v, None), ('original_fallback', None)); self.assertEqual(events, [])
        with namespace['stream_scope'](0):
            for length in (8768, 32768):
                q, k, v = Tensor('Q', (1, 32, length, 512)), Tensor('K', (1, 4, length, 512)), Tensor('V', (1, 4, length, 512))
                self.assertEqual(function(module, q, k, v, None), ('original_fallback', None))
            q, k, v = Tensor('Q', (1, 32, 8767, 512)), Tensor('K', (1, 4, 8767, 512)), Tensor('V', (1, 4, 8767, 512))
            self.assertEqual(function(module, q, k, v, None), ('eligible_original_forward', None))
        self.assertFalse(any(row[0] in ('submit', 'drain', 'record_input') for row in events))
        self.assertEqual(namespace['scope_readout']()['fallback_lengths'], {'8768': 1, '32768': 1})

    def test_original_math_traversal_drains_and_return_AST_unchanged(self):
        original = ast.parse((LAB / 'adapters/gemma_tiled_efficient_training_v8.py').read_text())
        candidate = ast.parse(LEAF.read_text())
        first = next(node for node in ast.walk(original) if isinstance(node, ast.FunctionDef) and node.name == 'backward')
        second = next(node for node in ast.walk(candidate) if isinstance(node, ast.FunctionDef) and node.name == 'backward')
        for name in ('q', 'k', 'v', 'output', 'gradients', 'groups', 'kv_chunk', 'q_stop', 'k_start', 'head_end'):
            def assignment(tree):
                return next(node for node in ast.walk(tree) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
            self.assertEqual(ast.dump(assignment(first)), ast.dump(assignment(second)), name)
        for target in ('start', 'head', 'q_start'):
            def traversal(tree):
                return next(node for node in ast.walk(tree) if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == target).iter
            self.assertEqual(ast.dump(traversal(first)), ast.dump(traversal(second)))
        drains = lambda tree: [ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr in ('copy_', 'add_')]
        self.assertEqual(drains(first), drains(second))
        self.assertEqual(ast.dump(first.body[-1]), ast.dump(second.body[-1]))

    def test_generated_actual_passed_predicate_accepts_four_and_rejects_wrong_evidence(self):
        # Compile exactly the two generated assignments executed by run_component.
        nodes = [node for node in ast.walk(global_probe.component_tree())
                 if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                 and target.id == 'passed' for target in node.targets)]
        self.assertEqual(len(nodes), 2)
        code = compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes), type_ignores=[])), '<actual-generated-passed>', 'exec')
        correct = {'mode': 'four_stable_streams_original_inner_calls', 'calls': 72,
            'drained_calls': 72, 'max_pending_calls': 4, 'stream_count': 4,
            'stream_handles': [101, 102, 103, 104], 'original_CPU_add_order': True,
            'original_head_chunk': 4, 'original_query_chunk': 1024}
        def result(readout, wrong_bytes=False):
            checks = {phase: {label: {'exact_equal': True, 'raw_bytes_exact': True}
                for label in ('forward', 'dQ', 'dK', 'dV')}
                for phase in ('candidate', 'baseline_after')}
            if wrong_bytes: checks['candidate']['dK']['raw_bytes_exact'] = False
            scope = {'checks': checks, 'readout': readout}
            exec(code, scope)
            return scope['passed']
        self.assertTrue(result(correct))
        self.assertFalse(result({**correct, 'mode': 'two_stable_streams_original_inner_calls'}))
        self.assertFalse(result({**correct, 'max_pending_calls': 2}))
        self.assertFalse(result(correct, wrong_bytes=True))
        for probe, _ in PAIRS:
            self.assertIn(correct['mode'], probe.run_component.__code__.co_consts)
            self.assertNotIn('two_stable_streams_original_inner_calls', probe.run_component.__code__.co_consts)
        # The preserved V1 generated predicate reproduces the review finding.
        import V8_global8767_four_stream_component_v1 as preserved
        previous = [node for node in ast.walk(preserved.component_tree())
                    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id == 'passed' for target in node.targets)]
        old_code = compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(previous), type_ignores=[])), '<preserved-V1-passed>', 'exec')
        checks = {phase: {label: {'exact_equal': True, 'raw_bytes_exact': True}
            for label in ('forward', 'dQ', 'dK', 'dV')} for phase in ('candidate', 'baseline_after')}
        old_scope = {'checks': checks, 'readout': correct}
        exec(old_code, old_scope)
        self.assertFalse(old_scope['passed'])

    def test_worker_preflight_ownership_and_default_dry_namespace(self):
        for probe, parent in PAIRS:
            self.assertEqual(probe.CONTRACT['candidate'], LEAF.stem)
            self.assertIs(probe.execution_gate.__globals__['preflight'], probe.preflight)
            self.assertIs(probe.memory_snapshot.__globals__['require_memory'], probe.require_memory)
            with patch.object(sys, 'argv', ['child']), patch.object(probe, 'run', side_effect=AssertionError('runtime')), patch('sys.stdout', new_callable=io.StringIO) as output:
                probe.main()
            self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
            self.assertEqual(parent.build.__defaults__, (None,))
            self.assertEqual(parent.live_preflight.__globals__['O'], probe.OUT)
            tree = global_probe.component_tree()
            self.assertEqual(len([node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == 'measured']), 2)

    def test_exact_component_preflight_and_actual_original_owner_gate(self):
        helper = owner_checks.NamespaceChecks()
        for probe, parent in PAIRS:
            config = json.loads(probe.CONFIG.read_text())
            with patch.object(probe.shared, 'digest', side_effect=lambda path: config['source_sha256'][str(Path(path).relative_to(probe.ROOT))]), patch.object(probe.shared, 'model_identity'):
                self.assertEqual(probe.preflight(probe.CONFIG)[0]['command'][-3], '--component')
            manifest, _ = helper.invoke_gate(probe)
            self.assertEqual(manifest['id'], probe.IDENT)
            with self.assertRaises(RuntimeError):
                helper.invoke_gate(probe, lambda m, o, t, b, p, e: e.update(CUDA_VISIBLE_DEVICES='6'))

    def test_child_script_default_dry_from_actual_script_directory(self):
        for probe, _ in PAIRS:
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
            process = subprocess.run(['/usr/bin/python3', '-B', str(Path(probe.__file__).resolve())],
                cwd=LAB.parent, env=env, capture_output=True, text=True, timeout=10, check=True)
            row = json.loads(process.stdout)
            self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['id'], probe.IDENT)
            self.assertFalse(row['runtime_enabled'])


if __name__ == '__main__': unittest.main()
