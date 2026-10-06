"""Bound P4 CPU checks; fake rank metadata stops before all resource operations."""
import ast
import copy
import io
import json
from pathlib import Path
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_P4_fresh_restore_v1 as closure


class StopBeforeOps(Exception):
    pass


class BoundP4CPU(unittest.TestCase):
    def test_exact_original_AST_body_after_only_bound_literal_changes(self):
        original = ast.parse(closure.source.read_text()); reverted = copy.deepcopy(closure.tree)
        reverted.body.append(copy.deepcopy(closure._entry))
        for before, after in zip(ast.walk(original), ast.walk(reverted), strict=True):
            self.assertIs(type(before), type(after))
            if isinstance(before, ast.Constant) and before.value != after.value: after.value = before.value
        self.assertEqual(ast.dump(reverted, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(closure.counts, {'update_count': 5, 'AdamW_step': 1, 'remaining': 1})
        self.assertEqual(closure.seen, closure.expected)
        self.assertEqual((closure.replacements[311405], closure.replacements[3786754],
            closure.replacements['83100206ee664a7a8b2401b2e66eca00']),
            (585920, 7165738, 'e546ca7efd8942bf8304880304fe8e85'))
        self.assertEqual(closure.replacements[1566], 1590); self.assertEqual(closure.replacements[264], 288)

    def test_default_script_dry_never_reads_restore_metadata_or_instantiates_ops(self):
        output = io.StringIO()
        with patch.object(sys, 'argv', [closure.__file__]), \
                patch.object(closure.owned, 'Ops', side_effect=AssertionError('No resource actions')) as ops, \
                redirect_stdout(output):
            runpy.run_path(closure.__file__, run_name='__main__')
        dry = json.loads(output.getvalue())
        self.assertTrue(dry['CPU_dry_only']); self.assertFalse(dry['actual_fresh_resume_qualified'])
        self.assertEqual(dry['fixed_restore_id'], 'RESUMNATIVEK6RESTOREV6P4')
        self.assertEqual(dry['resource_actions'], 0); ops.assert_not_called()

    def fixture(self):
        owner = {'main_pid': 585920, 'main_start_ticks': 7165738,
            'invocation_id': 'e546ca7efd8942bf8304880304fe8e85'}
        manifest = {'source_sha256': {'CPU_fixture': 'a' * 64}}
        table = {closure.OUT / 'parent_owned_v1.json': owner, closure.OUT / 'manifest.json': manifest,
            closure.LAB / 'inventory/hardware.json': {'gpus': [{'uuid': f'CPU_fixture_{i}'} for i in range(6)]}}
        for rank in range(6):
            table[closure.OUT / f'rank_{rank}_result.json'] = {
                'status': 'restore_only_full_genuine_segment_complete', 'rank': rank,
                'cuda_local_rank': rank, 'uuid': f'CPU_fixture_{rank}', 'invocation_id': owner['invocation_id'],
                'manifest_sha256': 'e' * 64, 'source_sha256': manifest['source_sha256'],
                'adapter_sha256': '42b68a3436c33f272c0c0503c782c65d3b221a01734ef27a70ad44c3053cdbad',
                'optimizer_steps': 0, 'optimizer_admission': False, 'updates_completed_unchanged': 4,
                'CPU_CUDA_RNG_exact': True, 'exported_vs_restored_scores_exact': True,
                'frozen_base_sentinels_unchanged': True,
                'optimizer_state': {'tensor_count': 1, 'optimizer_step_values': [4.0]},
                'input_tokens': 1590, 'sampled_actions': 288, 'sampled_action_scores': [0.1] * 288,
                'evaluation_source': {'full_segment': True, 'prepared_rollout_index': 0, 'segment_index': 0},
                'consumed_prepared_sha256': '12b3ad1b746e40beb09f7ffdcd1f8f9ed7a0ddbcc15a0a4bcca79bd14a10a47b',
                'worker_pid': 1000 + rank, 'worker_start_ticks': 10000 + rank}
        return table

    def test_valid_fake_rows_stop_before_ops_and_bad_geometry_or_owner_refuse(self):
        for case in ('valid_fixture', 'wrong_owner', 'wrong_geometry', 'wrong_update_count'):
            table = self.fixture()
            if case == 'wrong_owner': table[closure.OUT / 'parent_owned_v1.json']['main_pid'] += 1
            if case == 'wrong_geometry': table[closure.OUT / 'rank_5_result.json']['sampled_actions'] = 264
            if case == 'wrong_update_count': table[closure.OUT / 'rank_5_result.json']['updates_completed_unchanged'] = 3
            with self.subTest(case=case), patch.object(closure, 'load', side_effect=lambda path: table[path]), \
                    patch.object(closure.owned, 'sha', return_value='e' * 64), \
                    patch.object(Path, 'exists', return_value=False), \
                    patch.object(closure.owned, 'Ops', side_effect=StopBeforeOps) as ops:
                with self.assertRaises(StopBeforeOps if case == 'valid_fixture' else RuntimeError): closure.main()
                self.assertEqual(ops.call_count, int(case == 'valid_fixture'))


if __name__ == '__main__':
    unittest.main()
