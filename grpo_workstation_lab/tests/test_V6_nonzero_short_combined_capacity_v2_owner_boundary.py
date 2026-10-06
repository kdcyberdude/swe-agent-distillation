"""Real owner-gate CPU facts; no subprocess, CUDA, service or lease actions."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import V6_nonzero_short_combined_capacity_worker_v2 as worker
import launch_V6_nonzero_short_combined_capacity_parent_v2 as parent


class OwnerBoundaryTests(unittest.TestCase):
    def setUp(self):self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'');self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self):self.assertFalse(torch.cuda.is_initialized())

    def facts(self):
        ident='RESUMNATIVEK6RESTOREV6CAPACITYP2G3B';unit='grpo-lab-'+ident.lower()+'.service'
        coordinator=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(parent.__file__)),
            '--coordinator','--manifest',str(LAB/'experiments'/ident/'manifest.json')]
        request={'cpu_threads':24,'host_ram_peak_gib_estimate':160,'host_ram_reserve_gib':32,
            'timeout_seconds':1800,'timeout_stop_seconds':10,'gpu_uuids':['CPU_UUID_'+str(i) for i in range(6)],'ports':[29806],'docker_slots':0}
        manifest={'id':ident,'unit':unit,'resource_request':request,'command':['/usr/bin/env',*coordinator],'coordinator_command':coordinator}
        group=f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}'
        owner={'main_pid':12345,'main_start_ticks':999,'invocation_id':'CPU_TEST_INVOCATION','control_group':group}
        props={'ActiveState':'active','MainPID':'12345','InvocationID':owner['invocation_id'],'ControlGroup':group,
            'CPUQuotaPerSecUSec':'24s','MemoryMax':str(192*2**30),'MemorySwapMax':'0','RuntimeMaxUSec':'1800s',
            'TimeoutStopUSec':'10s','KillMode':'control-group','Restart':'no'}
        state={'active_lab_jobs':[{'id':ident,'unit':unit,'main_pid_at_launch':'12345',**request}]}
        return manifest,owner,props,state

    def invoke(self,manifest,owner,props,state,actual=None):
        group=owner['control_group'];pid=owner['main_pid'];original_read=Path.read_text
        stat='12345 (CPU owner fixture) '+' '.join(['0']*19+['999'])
        texts={'/proc/self/cgroup':'0::'+group,f'/proc/{pid}/cgroup':'0::'+group,f'/proc/{pid}/stat':stat,
            str(ROOT/'grpo_workstation_lab/orchestration/state.json'):json.dumps(state)}
        blobs={f'/proc/{pid}/cmdline':'\0'.join(actual or manifest['coordinator_command']).encode()+b'\0',
            f'/proc/{pid}/environ':('INVOCATION_ID='+owner['invocation_id']).encode()+b'\0'}
        with (patch.object(worker._capacity_ownership_v2.subprocess,'run',return_value=SimpleNamespace(
            stdout='\n'.join(key+'='+value for key,value in props.items()))) as read_systemd,
            patch.object(Path,'read_text',lambda path,*args,**kwargs:texts[str(path)] if str(path) in texts else original_read(path,*args,**kwargs)),
            patch.object(Path,'read_bytes',lambda path:blobs[str(path)]),
            patch.dict(os.environ,{'INVOCATION_ID':owner['invocation_id']})):
            worker.coordinator_owner_gate(manifest,owner)
            read_systemd.assert_called_once()

    def test_real_owner_gate_accepts_exact_coordinator_and_refuses_changed_live_facts(self):
        manifest,owner,props,state=self.facts();self.invoke(manifest,owner,props,state)
        with self.assertRaisesRegex(RuntimeError,'command or environment'):
            self.invoke(manifest,owner,props,state,[*manifest['coordinator_command'],'--UNREVIEWED'])
        for key,value in (('InvocationID','WRONG'),('MemoryMax',str(191*2**30)),('CPUQuotaPerSecUSec','23s'),('Restart','always')):
            with self.assertRaises(RuntimeError):self.invoke(manifest,owner,{**props,key:value},state)
        changed=copy.deepcopy(state);changed['active_lab_jobs'][0]['ports']=[29807]
        with self.assertRaisesRegex(RuntimeError,'resource lease'):self.invoke(manifest,owner,props,changed)

    def test_owner_AST_retains_every_original_check_and_only_named_command_bindings_change(self):
        import inspect
        expected=ast.parse(inspect.getsource(worker._capacity_ownership_v2.original_owner_gate))
        expected.body[0].name='_coordinator_owner_core_v2'
        for node in ast.walk(expected):
            if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='entry':node.value=ast.parse("command.index(manifest['coordinator_command'][0])",mode='eval').body
            elif isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='allowed':node.value=ast.parse("[manifest['coordinator_command']]",mode='eval').body
        self.assertEqual(ast.dump(expected,include_attributes=False),ast.dump(worker._owner_tree_v2,include_attributes=False))
        self.assertEqual(worker._owner_header_changes_v2,1);self.assertEqual(worker._preflight_path_changes_v2,1)
        self.assertIs(worker.run.__code__,worker._capacity_owner_worker_v2.run.__code__)
        self.assertIs(worker.load_current_checkpoint.__code__,worker._capacity_owner_worker_v2.load_current_checkpoint.__code__)
        self.assertIs(parent.worker,worker);self.assertEqual(parent._validate_changes_v2,1)

    def test_exact_six_rank_child_command_refuses_before_native_preparation(self):
        path=LAB/'experiments/RESUMNATIVEK6RESTOREV6CAPACITYP2G3B/manifest.json'
        coordinator=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(parent.__file__)),'--coordinator','--manifest',str(path)]
        child=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=6','--max-restarts=0','--master-addr=127.0.0.1',
            '--master-port=29806',str(Path(worker.__file__)),'--manifest',str(path)]
        prefix=['/usr/bin/env','--chdir='+str(ROOT),'CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
            'QAT_LAB_GPU_LEASE=1','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','CUBLAS_WORKSPACE_CONFIG=:4096:8']
        manifest={'optimizer_steps':0,'optimizer_admission':False,'production_admission':False,'input_consumption':False,
            'candidate_checkpoint_consumption':False,'checkpoint_loads':1,'comparison_branches':list(worker.benchmark.BRANCHES),
            'comparison_tolerance':None,'resource_request':{'host_ram_peak_gib_estimate':160,'host_ram_reserve_gib':32,'ports':[29806],'timeout_seconds':1800},
            'coordinator_command':coordinator,'capacity_worker_command':child,'command':prefix+coordinator}
        for index,value in ((1,'--nproc-per-node=5'),(5,str(worker._capacity_owner_worker_v2.__file__))):
            wrong=copy.deepcopy(manifest);wrong['capacity_worker_command'][index]=value
            with (patch.object(worker.controls,'read_json',return_value=wrong),patch.object(worker,'source_gate'),
                patch.object(worker,'_current_state_preflight',return_value=(wrong,{},None)),
                patch.object(worker.benchmark,'prepare',side_effect=AssertionError('Must refuse before native preparation'))):
                with self.assertRaisesRegex(ValueError,'six-rank child'):worker.preflight(path)

    def test_old506_bytes_unchanged_and_additive_parent_remains_CPU_held(self):
        old=json.loads((LAB/'reports/V6_nonzero_short_combined_capacity_v1_CPU_candidate.json').read_text())
        self.assertEqual(len(old['source_sha256']),506)
        for name,digest in old['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
        manifest,ready=parent.build(SimpleNamespace(update=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['GPU_launch_performed'])


if __name__=='__main__':unittest.main(verbosity=2)
