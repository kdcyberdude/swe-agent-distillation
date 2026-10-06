"""Fixed fresh fallback controls and unchanged provenance before native joins."""
import argparse
import ast
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import launch_fresh_grounded_K6_task5_24_parent_v1 as launcher
import fresh_grounded_K6_group_entry_task5_24_v1 as collector
import test_fresh_grounded_K6_collector_v3 as prior


class Task5Fallback(unittest.TestCase):
    def args(self):
        return argparse.Namespace(id='FRESHHEADK6FASTAPI5QUAL1', task='fastapi_14301', iteration=1,
            seed_base=2026100480, parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self):
        return prior.BoundedHeadCollector().binding()

    def test_fresh_six_task5_baseline_call_output_cap_and_only_earlier_compaction(self):
        manifest = launcher.build(self.args(), self.binding())
        self.assertEqual(manifest['task_number'], 5)
        self.assertTrue(manifest['legacy_development_exposure_preserved'])
        self.assertEqual(manifest['prespecified_six_seeds'], list(range(2026100480, 2026100486)))
        self.assertEqual(manifest['maximum_calls'], 24)
        self.assertTrue(manifest['conditional_fallback_if_no_qualified_mixed_current_group'])
        self.assertFalse(manifest['rewards_prespecified_or_targeted'])
        for row in manifest['episodes']:
            argv = row['argv']
            for flag, expected in (('--max-steps', '24'), ('--tool-timeout-seconds', '60'),
                ('--compaction-threshold', '8192'), ('--context', '32768'), ('--max-output-tokens', '2048')):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
        req = manifest['resource_request']
        self.assertEqual((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots']),
            (9840, 20, 6, 2))

    def test_other_task_old_seeds_or_uncorrected_actor_refused(self):
        for field, value in (('task', 'requests_7505'), ('seed_base', 2026100420), ('episode_seconds', 1800)):
            args = self.args(); setattr(args, field, value)
            with self.assertRaises(ValueError):
                launcher.build(args, self.binding())
        with self.assertRaisesRegex(ValueError, 'Corrected new actor'):
            launcher.build(self.args(), prior.fixture_binding())

    def test_actual_validator_24_controls_pass_to_independent_grader_gate_and_60_refused(self):
        manifest = launcher.build(self.args(), self.binding())
        row = manifest['episodes'][0]
        expected = next(node for node in ast.walk(collector._tree)
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'expected' for target in node.targets))
        raw = eval(compile(ast.Expression(expected.value), 'CPU-expected-controls', 'eval'),
            {**collector.__dict__, 'row': row, 'policy': manifest['binding']['policy'], 'binding': manifest['binding']})
        with patch.object(collector.c, 'load', return_value=raw):
            with self.assertRaisesRegex(ValueError, 'Independent snapshot and grader provenance'):
                collector.validate_episode(row, Path(row['output_directory']), manifest)
            raw['max_steps'] = 60
            with self.assertRaisesRegex(ValueError, 'Actual episode controls changed'):
                collector.validate_episode(row, Path(row['output_directory']), manifest)
        self.assertEqual((collector._caps, collector._thresholds), (1, 1))
        self.assertTrue(any(isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'prepare.__kwdefaults__'
            for node in ast.walk(collector._tree)))
        self.assertIs(collector.validate_episode.__globals__, collector.__dict__)


if __name__ == '__main__':
    unittest.main()
