"""CPU binding seam tests; injected adapter result is not runtime evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import e2b_chat_adapter_offpolicy_v1_readout_v2 as reader

HERE=Path(__file__).resolve().parent


class Binding(unittest.TestCase):
    def setUp(self):
        self.packet=json.loads((HERE/'e2b_chat_adapter_offpolicy_v1_packet.json').read_text())
        base=self.packet['retained_base_comparison']
        self.injected={'status':'saved_adapter_behavior_evidence_complete','source_sha256':{},
            'arithmetic_mode':self.packet['arithmetic_mode'],'retained_base_comparison':base,
            'actual_adapter_comparison':{'actor_raw_logprobs':self.packet['case']['actor_scores'],
                'native_teacher_forced_logprobs':self.packet['case']['actor_scores'],'passed':True}}

    def check(self,mutate=None):
        packet=copy.deepcopy(self.packet)
        if mutate:mutate(packet)
        with tempfile.TemporaryDirectory() as name:
            job=Path(name);(job/'sources').mkdir()
            data=json.dumps(packet).encode();digest=hashlib.sha256(data).hexdigest()
            (job/'sources'/digest).write_bytes(data)
            pins={str(HERE/'e2b_chat_adapter_offpolicy_v1_packet.json'):digest,
                **{str(HERE/n):reader.sha(HERE/n) for n in (
                'e2b_chat_adapter_offpolicy_v1_readout.py','e2b_chat_fp32_attention_v3_readout.py')}}
            (job/'job.json').write_text(json.dumps({'source_sha256':pins}))
            (job/'receipt.json').write_text(json.dumps({'command':['worker','--packet',str(HERE/'e2b_chat_adapter_offpolicy_v1_packet.json')]}))
            with patch.object(reader,'adapter_actual',return_value=self.injected):return reader.detailed(job)

    def test_valid_original_bindings_do_not_promote_failed_correspondence(self):
        result=self.check()
        self.assertEqual(result['status'],'saved_two_case_behavior_mechanics_valid')
        self.assertFalse(result['raw_both_correspondence_pass'])
        self.assertFalse(result['old_two_chat_density_pass'])
        self.assertFalse(result['offpolicy_runtime_admitted'])
        self.assertFalse(result['wholecycle_admission'])

    def test_same_request_id_with_changed_input_rejected(self):
        def change(p):p['case']['segment']['input_ids'][0]+=1
        with self.assertRaises(AssertionError):self.check(change)

    def test_changed_full_adapter_or_checkpoint_rejected(self):
        mutations=[lambda p:p['adapter'].__setitem__('source_full_adapters_sha256','0'*64),
            lambda p:p.__setitem__('full_checkpoint_sha256','0'*64)]
        for change in mutations:
            with self.subTest(change=change),self.assertRaises(AssertionError):self.check(change)


if __name__=='__main__':unittest.main()
