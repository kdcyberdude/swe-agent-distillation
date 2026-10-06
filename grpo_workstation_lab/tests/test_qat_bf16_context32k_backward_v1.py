from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / 'grpo_workstation_lab/adapters'))
import qat_bf16_context32k_backward_v1 as probe


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(bos_token_id=2,vocab_size=300,final_logit_softcapping=3.0)
        self.embedding = torch.nn.Embedding(300,4,dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(4,300,bias=False,dtype=torch.bfloat16)
        self.q_A = torch.nn.Linear(4,32,bias=False,dtype=torch.bfloat16)
        self.q_B = torch.nn.Linear(32,4,bias=False,dtype=torch.bfloat16)
        self.v_A = torch.nn.Linear(4,32,bias=False,dtype=torch.bfloat16)
        self.v_B = torch.nn.Linear(32,4,bias=False,dtype=torch.bfloat16)
        self.embedding.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)
        torch.nn.init.zeros_(self.q_B.weight)
        torch.nn.init.zeros_(self.v_B.weight)

    def forward(self, ids):
        x = self.embedding(ids)
        return x + 2*self.q_B(self.q_A(x)) + 2*self.v_B(self.v_A(x))


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_actual_32768_token_path_has_finite_nonzero_b_gradients_and_frozen_base(self):
        torch.manual_seed(7)
        policy = TinyPolicy()
        before = policy.lm_head.weight.clone()
        ids, positions = probe.diagnostic_inputs(policy.config,'cpu')
        self.assertEqual((len(ids),len(positions)),(32768,16384))
        self.assertEqual((positions[0].item(),positions[-1].item()),(16384,32767))
        reference_hidden = policy(ids.unsqueeze(0)).squeeze(0)
        logits = policy.lm_head(reference_hidden.index_select(0,positions-1))
        reference = -torch.log_softmax((torch.tanh(logits/3.0)*3.0).float(),-1).gather(1,ids[positions,None]).mean().item()
        loss = probe.forward_backward(policy,ids,positions)
        self.assertAlmostEqual(loss,reference,places=5)
        for parameter in (policy.q_B.weight,policy.v_B.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.float().norm().item(),0)
        for parameter in (policy.q_A.weight,policy.v_A.weight):
            self.assertEqual(parameter.grad.float().norm().item(),0)
        self.assertIsNone(policy.embedding.weight.grad)
        self.assertIsNone(policy.lm_head.weight.grad)
        self.assertTrue(torch.equal(before,policy.lm_head.weight))

    def test_shorter_input_or_action_count_cannot_claim_32k_capacity(self):
        policy = TinyPolicy()
        ids, positions = probe.diagnostic_inputs(policy.config,'cpu')
        for short_ids, short_positions in ((ids[:-1],positions),(ids,positions[:-1])):
            with self.assertRaisesRegex(ValueError,'exactly16384'):
                probe.forward_backward(policy,short_ids,short_positions)

    def test_execution_without_parent_lease_stops_before_manifest_or_cuda(self):
        with patch.dict(probe.os.environ,{},clear=True), patch.object(probe.torch.cuda,'set_device') as cuda:
            with self.assertRaisesRegex(RuntimeError,'QAT_LAB_GPU_LEASE'):
                probe.run()
            cuda.assert_not_called()

    def test_actual_admission_gate_accepts_exact_owner_and_rejects_changed_source_review_or_start(self):
        for fault in (None,'source','review','start'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                out=root/'out'
                out.mkdir()
                source=root/'source.py'
                source.write_text('original')
                manifest={'id':probe.RUN_ID,'synthetic_capacity_only':True,'sequence_tokens':32768,'optimizer_steps':0,
                    'source_sha256':{'source.py':hashlib.sha256(source.read_bytes()).hexdigest()}}
                path=out/'manifest.json'
                path.write_text(json.dumps(manifest))
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                report=root/'review.json'
                report.write_text(json.dumps({'approval_marker':'APPROVED_BF16_CONTEXT32K_BACKWARD_V1','manifest_sha256':digest}))
                (out/'parent_admission_v1.json').write_text(json.dumps({'manifest_sha256':digest,'review_path':'review.json',
                    'review_sha256':hashlib.sha256(report.read_bytes()).hexdigest()}))
                tick=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
                (out/'parent_owned_v1.json').write_text(json.dumps({'main_pid':os.getpid(),'main_start_ticks':tick+(fault=='start'),'invocation_id':'a'*32}))
                if fault=='source':
                    source.write_text('changed')
                if fault=='review':
                    report.write_text('{}')
                original_read=Path.read_text
                def read(target,*args,**kwargs):
                    if str(target)=='/proc/self/cgroup':
                        return '0::/user.slice/grpo-lab-bf16context32kbackward1.service'
                    return original_read(target,*args,**kwargs)
                with patch.object(probe,'ROOT',root),patch.object(probe,'OUT',out),patch.object(probe,'MANIFEST',path), \
                        patch.object(probe,'require_lease'),patch.dict(probe.os.environ,{'INVOCATION_ID':'a'*32}), \
                        patch.object(Path,'read_text',read),patch.object(probe.torch.cuda,'set_device') as cuda:
                    if fault:
                        with self.assertRaises(RuntimeError):
                            probe.execution_gate()
                    else:
                        self.assertEqual(probe.execution_gate(),manifest)
                    cuda.assert_not_called()


if __name__ == '__main__':
    unittest.main()
