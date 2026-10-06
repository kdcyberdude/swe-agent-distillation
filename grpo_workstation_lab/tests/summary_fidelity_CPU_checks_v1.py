"""Small synthetic CPU fixtures test evidence handling; never policy qualification."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import summary_fidelity_CPU_readout_v1 as module

class Fidelity(unittest.TestCase):
    def test_live_prefix_excludes_partial_line(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as tmp:
            path=Path(tmp)/'rows.jsonl';path.write_bytes(b'{"event":"complete"}\n{"event":')
            rows,proof=module.snapshot(path)
            self.assertEqual(rows,[{'event':'complete'}]);self.assertEqual(proof['complete_prefix_bytes'],21)
            self.assertEqual(proof['incomplete_tail_bytes'],9);self.assertFalse(proof['full_final_file_hash_claim'])
    def test_exact_commands_exit_codes_are_not_semantic_pass(self):
        source=[{'source_message_index':2,'message':{'role':'assistant','tool_calls':[
            {'id':'a','function':{'name':'bash','arguments':json.dumps({'command':'pytest tests/test_x.py'})}}]}},
            {'source_message_index':3,'message':{'role':'tool','tool_call_id':'a','content':'<returncode>124</returncode>timed out'}}]
        row=module.command_results(source)[0]
        self.assertEqual(row['exit_code'],124);self.assertEqual(row['source_message_index'],3)
        self.assertEqual(row['command_source']['source_message_index'],2)
        self.assertEqual(row['semantic_interpretation'],'not_automatically_classified')
    def test_no_compaction_remains_unqualified(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as tmp:
            run=Path(tmp)
            with patch.object(module,'ALLOWED',(run,)):
                report=module.inspect(run)
            self.assertEqual(report['actual_compactions'],0)
            self.assertFalse(report['full_semantic_fidelity_qualified'])
            self.assertFalse(report['canonical_matched_policy_qualified'])

if __name__=='__main__':unittest.main()
