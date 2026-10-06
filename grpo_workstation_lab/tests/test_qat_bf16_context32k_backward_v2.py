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
import qat_bf16_context32k_backward_v2 as probe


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

    def test_wrong_owner_or_effective_caps_cannot_reach_cuda(self):
        from subprocess import CompletedProcess
        group=f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{probe.UNIT}'
        req={'gpu_uuids':['gpu']*6,'ports':[29688],'cpu_threads':16,'host_ram_peak_gib_estimate':160,
             'host_ram_reserve_gib':40,'docker_slots':0,'timeout_seconds':3600,'timeout_stop_seconds':90}
        command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=6']
        for fault in (None,'PID1','owner_group','worker_group','cmdline','env','ticks',
                      'CPU','RAM','swap','runtime','stop','lease'):
            with self.subTest(fault=fault):
                pid=1 if fault=='PID1' else 321
                owner={'main_pid':pid,'main_start_ticks':45,'invocation_id':'a'*32,'control_group':group}
                props={'ActiveState':'active','MainPID':str(pid),'InvocationID':'a'*32,'ControlGroup':group,
                       'CPUQuotaPerSecUSec':'16s','MemoryMax':str(200*1024**3),'MemorySwapMax':'0',
                       'RuntimeMaxUSec':'1h','TimeoutStopUSec':'1min 30s','KillMode':'control-group','Restart':'no'}
                changes={'CPU':('CPUQuotaPerSecUSec','1s'),'RAM':('MemoryMax','1024'),'swap':('MemorySwapMax','1024'),
                         'runtime':('RuntimeMaxUSec','1d'),'stop':('TimeoutStopUSec','1s')}
                if fault in changes:
                    key,value=changes[fault];props[key]=value
                lease={'id':probe.RUN_ID,'unit':probe.UNIT,'main_pid_at_launch':str(pid),**req}
                def text(path,*args,**kwargs):
                    if str(path)=='/proc/self/cgroup':return '0::'+('/system.slice/'+probe.UNIT if fault=='worker_group' else group)
                    if str(path)==f'/proc/{pid}/cgroup':return '0::'+('/init.scope' if fault=='owner_group' else group)
                    if str(path)==f'/proc/{pid}/stat':return '321 (process) '+ ' '.join(['0']*19+[str(46 if fault=='ticks' else 45)])
                    if str(path).endswith('/orchestration/state.json'):return json.dumps({'active_lab_jobs':[] if fault=='lease' else [lease]})
                    raise AssertionError(str(path))
                def raw(path):
                    if str(path).endswith('/cmdline'):return b'/sbin/init\0' if fault=='cmdline' else ('\0'.join(command)+'\0').encode()
                    if str(path).endswith('/environ'):return b'INVOCATION_ID=wrong\0' if fault=='env' else b'INVOCATION_ID='+b'a'*32+b'\0'
                    raise AssertionError(str(path))
                result=CompletedProcess([],0,'\n'.join(f'{k}={v}' for k,v in props.items()),'')
                with patch.object(probe.subprocess,'run',return_value=result),patch.object(Path,'read_text',text), \
                     patch.object(Path,'read_bytes',raw),patch.dict(probe.os.environ,{'INVOCATION_ID':'a'*32}), \
                     patch.object(probe.torch.cuda,'set_device') as cuda:
                    if fault:
                        with self.assertRaises(RuntimeError):probe.original_owner_gate({'command':command,'resource_request':req},owner)
                    else:
                        probe.original_owner_gate({'command':command,'resource_request':req},owner)
                    cuda.assert_not_called()


if __name__ == '__main__':
    unittest.main()
