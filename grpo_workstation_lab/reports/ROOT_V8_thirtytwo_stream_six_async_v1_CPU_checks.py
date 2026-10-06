"""Focused new-parent CPU-only protocol checks; no live operations."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import launch_ROOT_V8_thirtytwo_stream_six_async_v1 as parent


class Check(unittest.TestCase):
    def row(self):
        case = {'strict_component_pass': True,
            'runs': {phase: {'timing': {'peak_allocated_bytes': 1, 'peak_reserved_bytes': 12 * 2**30}}
                for phase in parent.leaf.ORDER},
            'checks': {phase: {label: {'raw_bytes_exact': True, 'exact_equal': True}
                for label in ('forward', 'dQ', 'dK', 'dV')} for phase in ('thirtytwo', 'eight_after')},
            'cross_saved_eight_exact': {phase: True for phase in parent.leaf.ORDER},
            'profiles': {'32': {'strict_bytes_pass': True}}}
        return {'optimizer_steps': 0, 'full_model_loaded': False,
            'cases': {name: json.loads(json.dumps(case)) for name in parent.leaf.CASES},
            'closed_stream_scopes': {mode: {'scope': {'inner_calls': 304, 'drained_calls': 304,
                'closed': True, 'state_cleared': True, 'all_streams_fenced': True}} for mode in ('eight', 'thirtytwo')}}

    def test_raw_cap_and_scope_guards(self):
        parent.validate_component_rank(self.row())
        for change in ('raw', 'cap', 'scope'):
            row = self.row(); case = next(iter(row['cases'].values()))
            if change == 'raw': case['checks']['thirtytwo']['dK']['raw_bytes_exact'] = False
            if change == 'cap': case['runs']['thirtytwo']['timing']['peak_reserved_bytes'] += 1
            if change == 'scope': row['closed_stream_scopes']['thirtytwo']['scope']['drained_calls'] = 303
            with self.subTest(change=change), self.assertRaises(Exception): parent.validate_component_rank(row)

    def test_effective_build_and_command(self):
        packet = {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0, 'source_sha256': {},
            'worker_preparation': {'path': '/tmp/CPU-worker-fixture.json', 'sha256': '0'*64}}
        with patch.object(parent.c, 'checked', return_value=packet), patch.object(parent, 'READY', Path(parent.__file__)), \
                patch.object(parent, 'READY_SHA', '0'*64), patch.object(parent, 'PEER', None):
            manifest, entry = parent.build()
        for flag in ('QAT_LAB_GPU_LEASE=1', 'PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync',
                'PYTORCH_ALLOC_CONF=backend:cudaMallocAsync'):
            self.assertIn(flag, manifest['command'])
        self.assertEqual(manifest['resource_request']['ports'], [29852])
        self.assertEqual(manifest['resource_request']['per_gpu_peak_vram_gib_estimate_by_index'], [13]*6)
        self.assertEqual(manifest['component_contract'], parent.leaf.CONTRACT)
        self.assertEqual(entry[1], str(parent.LEAF))
        self.assertNotIn('torch', sys.modules)

    def test_real_main_requires_all_exact_bindings(self):
        flags = ['--execute', '--preparation-sha', '1'*64, '--worker-review', '/tmp/CPU-review.json',
            '--worker-review-sha', '2'*64, '--preceding-closure-sha', '3'*64]
        seen = []
        with patch.object(sys, 'argv', [parent.__file__, *flags]), \
                patch.object(parent, 'build', return_value=({}, [])), \
                patch.object(parent, 'execute', side_effect=lambda *args: seen.append(parent.PRECEDING_SHA)):
            parent.main()
        self.assertEqual(seen, ['3'*64])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
