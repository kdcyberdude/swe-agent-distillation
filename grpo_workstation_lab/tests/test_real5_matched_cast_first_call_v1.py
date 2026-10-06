"""Focused reader checks on the actual immutable first-call evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_matched_cast_first_call_v1 as first


class FirstCallReaderTests(unittest.TestCase):
    def setUp(self):
        self.original = first.LAB / 'experiments/MATCHEDCASTFIRSTCALLCPU1/first_call_evidence_v1.json'
        self.evidence = json.loads(self.original.read_text())
        self.temporary = tempfile.TemporaryDirectory(prefix='.firstcall-CPU-', dir=first.LAB / 'experiments')
        self.path = Path(self.temporary.name) / 'evidence.json'

    def tearDown(self):
        self.temporary.cleanup()

    def read(self, evidence, excluded_pin=None):
        self.path.write_text(json.dumps(evidence))
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        pins = {**evidence['source_sha256'], str(self.path.relative_to(first.ROOT)): sha(self.path),
            str(Path(first.__file__).relative_to(first.ROOT)): sha(Path(first.__file__))}
        if excluded_pin is not None:
            pins.pop(excluded_pin)
        return first.validate_evidence({'path': str(self.path), 'sha256': sha(self.path)}, pins)

    def test_actual_case_reader_and_complete_append_prefix(self):
        evidence, case = self.read(self.evidence)
        self.assertEqual((len(case['prompt']), len(case['generated'])), (1302, 216))
        self.assertEqual(case['server_scores'], evidence['call']['selected_logprobs'])
        self.assertEqual(case['action_positions'], list(range(1302, 1518)))
        path = Path(self.temporary.name) / 'prefix.jsonl'
        path.write_bytes(b'{"row":0}\n{"row":')
        self.assertEqual(first.complete_prefix_rows(path), [({'row': 0}, '{"row":0}\n')])

    def test_actor_scope_or_case_tampering_is_rejected(self):
        for alteration in ('actor92', 'optimizer', 'K6', 'case_score', 'case_position', 'owner', 'source_row'):
            wrong = copy.deepcopy(self.evidence)
            if alteration == 'actor92': wrong['actor_arithmetic_candidate'] = 'QATSERVICEV92'
            elif alteration == 'optimizer': wrong['optimizer_admission'] = True
            elif alteration == 'K6': wrong['genuine_K6_group_qualified'] = True
            elif alteration == 'case_score': wrong['case']['server_scores'][0] -= .1
            elif alteration == 'case_position': wrong['case']['action_positions'][0] -= 1
            elif alteration == 'owner': wrong['original_service_owner']['main_pid'] += 1
            elif alteration == 'source_row': wrong['consumed_complete_jsonl_rows'][0]['line_sha256'] = '0'*64
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                self.read(wrong)

    def test_missing_worker_pin_rejected_before_gpu(self):
        link = self.evidence['join']['worker'][0]
        relative = str(Path(link['path']).relative_to(first.ROOT))
        with self.assertRaisesRegex(ValueError, 'source missing'):
            self.read(self.evidence, excluded_pin=relative)
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
