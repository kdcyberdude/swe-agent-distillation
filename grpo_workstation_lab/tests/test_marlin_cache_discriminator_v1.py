"""CPU tests for the discriminator's changed cache paths and selected rows."""
import ast
import inspect
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import marlin_cache_discriminator_v1 as probe
import qat_actor_native_marlin_linear_v1 as v1
import qat_actor_native_marlin_linear_v4 as v4


class ProbeTests(unittest.TestCase):
    def tearDown(self):
        v1.clear_native_marlin_caches()
        v4.clear_native_marlin_caches()
        self.assertFalse(torch.cuda.is_initialized())

    def test_saved_real_rows_are_preserved_at_every_M(self):
        selected = torch.load(LAB / 'reports/marlin_cache_discriminator_v1_selected_rows.pt',
            map_location='cpu', weights_only=True)['groups']
        source = torch.load(LAB / 'experiments/ACTOR93ACTUALNORMTWOCASEWORLD34090V1/rank_0_actual_norm_input_output_rows.pt',
            map_location='cpu', weights_only=True)['rows']
        receipt = probe.read_json(LAB / 'reports/marlin_cache_discriminator_v1_input_selection.json')
        for group in receipt['groups']:
            rows = selected[group['key']]
            self.assertTrue(torch.equal(rows, torch.stack([source[item['source_row_index']]['learner_output'] for item in group['rows']])))
            for count in probe.COUNTS:
                inputs = probe.geometry_inputs(rows, count)
                reproduced = torch.cat([x[0, :min(len(rows), count)] for x in inputs])
                self.assertTrue(torch.equal(reproduced, rows))

    def test_v1_keeps_CPU_entries_and_v4_evicts_on_layer_change(self):
        for native, retained in ((v1, True), (v4, False)):
            native.clear_native_marlin_caches()
            native._current_layer(0, 0)
            native._CPU_CACHE['sentinel'] = ('prepared',)
            native._METRICS['CPU_prepared_bytes'] = 7
            native._current_layer(0, 1)
            self.assertEqual('sentinel' in native._CPU_CACHE, retained)
            self.assertEqual(native._METRICS['CPU_prepared_bytes'], 7 if retained else 0)

    def test_projection_and_repacking_arithmetic_are_unchanged(self):
        for name in ('_native_prepared', '_native_forward'):
            lhs = ast.dump(ast.parse(inspect.getsource(getattr(v1, name))), include_attributes=False)
            rhs = ast.dump(ast.parse(inspect.getsource(getattr(v4, name))), include_attributes=False)
            if name == '_native_prepared':
                lhs = lhs.replace('Exact whole-checkpoint CPU native cache bound exceeded', 'Exact current-layer CPU native cache bound exceeded')
            self.assertEqual(lhs, rhs)

    def test_fresh_model_identity_and_CPU_preflight(self):
        manifest, selected = probe.preflight(LAB / 'configs/marlin_cache_discriminator_v1.json')
        self.assertEqual(manifest['resource_request']['physical_gpu_indices'], [0, 1, 5])
        self.assertEqual(len(selected['groups']), 6)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
