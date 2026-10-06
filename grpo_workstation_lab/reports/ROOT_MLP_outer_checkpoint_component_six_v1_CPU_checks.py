"""Focused CPU-only parent protocol fixtures; no worker/Torch import or runtime ops."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import launch_ROOT_MLP_outer_checkpoint_component_six_v1 as parent


class Check(unittest.TestCase):
    def rows(self):
        return [{'physical_index': i, 'strict_component_pass': True, 'source_bound': True,
            'optimizer_steps': 0, 'torch_peak_reserved_device_bytes': 8 * 2**30,
            'checks': {phase: {label: {'raw_bytes_exact': True, 'exact_equal': True}
                for label in ('forward', 'input_gradient')} for phase in ('candidate', 'baseline_after')}} for i in range(6)]

    def result(self):
        return {'kind': 'actual_MLP_outer_checkpoint_component_six_complete_v1',
            'strict_component_pass': True, 'source_bound': True, 'optimizer_steps': 0}

    def test_pass_and_precise_refusals(self):
        parent.validate_component_results(self.result(), self.rows())
        for key, value in [('strict_component_pass', False), ('source_bound', False),
                ('optimizer_steps', 1), ('torch_peak_reserved_device_bytes', 8 * 2**30 + 1),
                ('physical_index', 0)]:
            with self.subTest(key=key):
                rows = self.rows(); rows[5][key] = value
                with self.assertRaises(Exception): parent.validate_component_results(self.result(), rows)
        rows = self.rows(); rows[3]['checks']['candidate']['input_gradient']['raw_bytes_exact'] = False
        with self.assertRaises(Exception): parent.validate_component_results(self.result(), rows)

    def test_actual_build_contract_and_relative_source(self):
        contract = {'fixture': 'exact worker contract'}
        resource = {'physical_gpu_indices': list(range(6)), 'ports': [29850], 'cpu_threads': 16,
            'host_ram_peak_gib_estimate': 16, 'host_ram_reserve_gib': 8,
            'per_gpu_peak_vram_gib_estimate_by_index': [8]*6, 'per_gpu_reserve_gib': 2}
        packet = {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0,
            'source_sha256': {str(Path(parent.__file__)): parent.p.sha(Path(parent.__file__))},
            'worker_preparation': {'path': '/tmp/source-only-fixture.json', 'sha256': '0'*64},
            'component_contract': contract, 'resource_request': resource}
        with patch.object(parent.c, 'checked', return_value=packet), patch.object(parent, 'READY_SHA', '0'*64), \
                patch.object(parent, 'READY', Path(parent.__file__)), \
                patch.object(parent, 'link', return_value={'path': 'fixture', 'sha256': '0'*64}):
            manifest, entry = parent.build()
        self.assertEqual(manifest['component_contract'], contract)
        self.assertEqual(manifest['resource_request']['ports'], [29850])
        self.assertIn(str(Path(parent.__file__).relative_to(parent.R)), manifest['source_sha256'])
        self.assertTrue(all(not Path(x).is_absolute() for x in manifest['source_sha256']))
        self.assertEqual(entry[1], str(parent.LEAF))
        self.assertIn('QAT_LAB_GPU_LEASE=1', manifest['command'])
        self.assertNotIn('torch', sys.modules)

    def test_main_uses_explicit_packet_before_execute(self):
        seen = []
        with patch.object(sys, 'argv', [parent.__file__, '--execute', '--preparation-sha', '7'*64,
                    '--worker-review', '/tmp/source-only-review.json', '--worker-review-sha', '8'*64]), \
                patch.object(parent, 'build', return_value=({'fixture': True}, ['fixture'])), \
                patch.object(parent, 'execute', side_effect=lambda manifest, entry: seen.append(parent.READY_SHA)):
            parent.main()
        self.assertEqual(seen, ['7'*64])
        self.assertNotIn('torch', sys.modules)

    def test_admission_written_before_owned_dispatch(self):
        class StopBeforeRuntime(Exception): pass
        with tempfile.TemporaryDirectory() as td:
            artifact = Path(td) / 'MLPOUTERCHECKPOINT6V1'
            closed = {'status': 'pass', 'lease': {'ended': True}, **{k: {'path': '/tmp/source-only-fixture.json', 'sha256': '0'*64}
                for k in ('terminal', 'owner', 'manifest', 'results')}}
            def dispatch(manifest, output, callback, allowed):
                admission = json.loads((output / 'parent_admission_v1.json').read_text())
                self.assertIs(admission['all_selected_GPUs_released_before_launch'], True)
                self.assertEqual(admission['manifest_sha256'], parent.p.sha(output / 'manifest.json'))
                raise StopBeforeRuntime()
            with patch.object(parent, 'O', artifact), patch.object(parent.c, 'checked', return_value=closed), \
                    patch.object(parent.c, 'live_preflight', return_value={'CPU_mock': True}), \
                    patch.object(parent.c, 'launch_owned', side_effect=dispatch):
                with self.assertRaises(StopBeforeRuntime): parent.execute({'fixture': True}, ['fixture'])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
