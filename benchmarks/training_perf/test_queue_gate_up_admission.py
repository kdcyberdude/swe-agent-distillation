"""Targeted chart admission checks for the separately pinned SFT entry/draft."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from queue_screens import ROOT, execution_identity


class GateUpChartTests(unittest.TestCase):
    def test_all_rank_entry_identity_and_cleanup_required(self):
        worker = '/fixture/sft31_gate_up_sft_entry_v2.py'
        pins = {worker: 'entry', str(ROOT/'benchmarks/training_perf/sft.py'): 'sft',
            str(ROOT/'benchmarks/training_perf/research/sft31-gate-up-output-reuse-v1.draft.py'): 'draft'}
        reuse = {'mode': 'gate_up', 'entry_sha256': 'entry', 'native_draft_sha256': 'draft', 'norm_clear_alias_exact': True}
        result = {'source_sha256': 'sft', 'world_size': 6, 'gate_up_output_reuse': reuse}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory/'worker').mkdir()
            for rank in range(6):
                entry = {'rank': rank, 'mode': 'gate_up', 'entry_sha256': 'entry', 'SFT_sha256': 'sft',
                    'executed_native_sha256': 'draft', 'norm_clear_alias_exact': True,
                    'factory_selector_alias_exact': True, 'selected_before_native_use': True,
                    'source_sha256': pins}
                done = {'rank': rank, 'mode': 'gate_up', 'entry_sha256': 'entry', 'NCCL_destroyed': True,
                    'final_cache': {'GPU_gate_up_output_bytes': 0}}
                (directory/f'worker/gate-up-entry-rank{rank}.json').write_text(json.dumps(entry))
                (directory/f'worker/gate-up-completed-rank{rank}.json').write_text(json.dumps(done))
            valid, cohort, links = execution_identity(directory, result, {'source_sha256': pins}, worker)
            self.assertTrue(valid)
            self.assertEqual(cohort, {'SFT': 'sft', 'entry': 'entry', 'native_draft': 'draft'})
            self.assertEqual(len(links), 12)
            for key, value in [('native_draft_sha256', 'wrong'), ('entry_sha256', 'wrong')]:
                bad = copy.deepcopy(result)
                bad['gate_up_output_reuse'][key] = value
                self.assertFalse(execution_identity(directory, bad, {'source_sha256': pins}, worker)[0])
            done_path = directory/'worker/gate-up-completed-rank5.json'
            done = json.loads(done_path.read_text())
            done['NCCL_destroyed'] = False
            done_path.write_text(json.dumps(done))
            self.assertFalse(execution_identity(directory, result, {'source_sha256': pins}, worker)[0])


if __name__ == '__main__':
    unittest.main()
