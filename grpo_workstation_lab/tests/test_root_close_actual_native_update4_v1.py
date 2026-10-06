"""CPU fixtures stop before the first live terminal/resource operation."""
import ast
import copy
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
HISTORY = [
    '36f3212c4ed74288059271970b895403b82f263d3899f4c4af38de691982dd01',
    '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe',
    'c8e5fe83591b03df75a5b7bd5a5fa7dc5f7c4622240f64825f49259aad8bfc92',
    '12b3ad1b746e40beb09f7ffdcd1f8f9ed7a0ddbcc15a0a4bcca79bd14a10a47b']


class ReachedTerminalBoundary(Exception):
    pass


class ClosureChecks(unittest.TestCase):
    def setUp(self):
        self.owner = {'main_pid': 550241, 'main_start_ticks': 6675819,
            'invocation_id': '64e1e99d800b46e48c48d533c8a05d0c', 'control_group': '/fixture-only'}
        self.metadata = {'updates_completed': 4, 'source_policy_version': 'native-p3',
            'policy_version': 'native-p4', 'applied_prepared_sha256': list(HISTORY)}
        self.rows = {rank: {'rank': rank, 'optimizer_steps': 1, 'rounds': 24, 'real_segments': 24,
            'losses': [0.1] * 24, 'invocation_id': self.owner['invocation_id'],
            'worker_cgroup': '0::/fixture-only', 'maximum_real_segment_tokens': 9106, 'grad_norm': 0.3,
            'parity': {'calls': 144, 'actions': 60525, 'nonempty_compaction_intervals': 13}}
            for rank in range(6)}
        self.build_calls = []

        def load(path):
            name = Path(path).name
            if name == 'parent_owned_v1.json':
                return self.owner
            if name == 'training_state.json':
                return self.metadata
            if name.startswith('update-rank'):
                return self.rows[int(name.removeprefix('update-rank').removesuffix('.json'))]
            raise AssertionError('Unexpected fixture metadata read')

        def build(args):
            self.build_calls.append(args)
            self.assertEqual(args.id, 'RESUMNATIVEK6RESTOREV6P4')
            self.assertEqual(args.update, LAB / 'experiments/RESUMNATIVEK6UPDATE4/updated')
            self.assertFalse(args.execute)
            return {}, {'CUDA_initialized': False}

        def stop():
            raise ReachedTerminalBoundary('No terminal/resource operation executed')

        restore = SimpleNamespace(R=ROOT, G=LAB, c=SimpleNamespace(load=load), build=build)
        owned = SimpleNamespace(Ops=stop)
        path = LAB / 'orchestration/root_close_actual_native_update4_v1.py'
        spec = importlib.util.spec_from_file_location('closure_fixture', path)
        self.module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {'launch_resum_native_K6_restore_parent_v3': restore,
                'qatservicev90_eval_parent_support_v1': owned}):
            spec.loader.exec_module(self.module)

    def invoke(self):
        with mock.patch.object(sys, 'argv', ['fixture', '--execute']):
            self.module.main()

    def test_exact_guarded_adapter_inverse_AST(self):
        tree = copy.deepcopy(self.module.tree)
        inverse = {value: key for key, value in self.module.replacements.items()}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)) and node.value in inverse:
                node.value = inverse[node.value]
            elif isinstance(node, ast.Constant) and node.value == 4 and node.lineno in (38, 111):
                node.value = 2
            elif isinstance(node, ast.List) and [x.value for x in node.elts if isinstance(x, ast.Constant)] == HISTORY:
                node.elts = node.elts[:2]
        self.assertEqual(ast.dump(tree), ast.dump(ast.parse(self.module.source.read_text())))
        self.assertEqual(self.module.counts, 2)
        self.assertEqual(self.module.history, 1)
        self.assertTrue(all(count == 1 for count in self.module.seen.values()))

    def test_positive_fixture_reaches_only_terminal_boundary(self):
        with self.assertRaises(ReachedTerminalBoundary):
            self.invoke()
        self.assertEqual(len(self.build_calls), 1)

    def test_owner_and_four_update_history_refusals(self):
        for mapping, key, bad in [(self.owner, 'main_pid', 550242),
                (self.owner, 'main_start_ticks', 6675820), (self.owner, 'invocation_id', 'different'),
                (self.metadata, 'updates_completed', 3), (self.metadata, 'source_policy_version', 'native-p2'),
                (self.metadata, 'policy_version', 'native-p3'),
                (self.metadata, 'applied_prepared_sha256', HISTORY[:3]),
                (self.metadata, 'applied_prepared_sha256', HISTORY[::-1])]:
            with self.subTest(key=key, bad=bad):
                old = mapping[key]
                try:
                    mapping[key] = bad
                    with self.assertRaises(RuntimeError):
                        self.invoke()
                finally:
                    mapping[key] = old

    def test_complete_rank_coverage_refusals(self):
        row = self.rows[5]
        for mapping, key, bad in [(row, 'optimizer_steps', 0), (row, 'maximum_real_segment_tokens', 9105),
                (row, 'rounds', 23), (row, 'grad_norm', float('nan')),
                (row, 'worker_cgroup', '0::/other-owner'), (row['parity'], 'calls', 143),
                (row['parity'], 'actions', 60524), (row['parity'], 'nonempty_compaction_intervals', 12)]:
            with self.subTest(key=key, bad=bad):
                old = mapping[key]
                try:
                    mapping[key] = bad
                    with self.assertRaises(RuntimeError):
                        self.invoke()
                finally:
                    mapping[key] = old

    def test_dry_default_never_reads_metadata_or_constructs_ops(self):
        stream = io.StringIO()
        with mock.patch.object(sys, 'argv', ['fixture']), redirect_stdout(stream):
            self.module.main()
        self.assertEqual(json.loads(stream.getvalue()), {'status': 'future_completed_update4_close_only',
            'service_actions': 0, 'lease_mutations': 0})
        self.assertEqual(self.build_calls, [])


if __name__ == '__main__':
    unittest.main()
