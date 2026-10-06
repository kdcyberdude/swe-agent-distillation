from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import ast,json,os,sys,tempfile,unittest
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import qat_native_marlin_BASE_repeat_control_worker_v1 as w
import qat_native_marlin_BASE_repeat_control_comparison_v1 as b
import launch_qat_native_marlin_BASE_repeat_control_parent_v1 as p
assert not torch.cuda.is_initialized()
class Boundary(Exception):pass
class PeerControlCheck(unittest.TestCase):
 def test_effective_three_branch_reset_init_and_original_gate_binding(self):
  for name in ['_control_run','reset_branch','load_initial_BASE','_original_control_preflight','owned_start']:
   self.assertIs(getattr(w,name).__globals__,w.__dict__)
  self.assertIs(w.benchmark,b)
  tree=w._run_tree
  loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='branch']
  self.assertEqual(len(loops),1);self.assertEqual(ast.literal_eval(loops[0].iter),b.BRANCHES)
  init=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='load_initial_BASE']
  reset=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='reset_branch']
  self.assertEqual((len(init),len(reset)),(1,1));self.assertNotIn(init[0],list(ast.walk(loops[0])))
  self.assertIn(reset[0],list(ast.walk(loops[0])))
  self.assertEqual(w._changes,{'branches':2,'comparison':1,'times':1,'positive':1,'evidence':1})
 def test_common_flag_restores_warn_only_and_refuses_before_CUDA(self):
  prior=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())
  with tempfile.TemporaryDirectory(prefix='peer-cache-repeat-CPU-') as directory:
   path=Path(directory)/'manifest.json';path.write_text(json.dumps({'control_deterministic_algorithms':True}))
   seen=[]
   def core(_):
    seen.append((torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled()))
    raise Boundary()
   try:
    torch.use_deterministic_algorithms(False,warn_only=True)
    with patch.dict(os.environ,{'CUBLAS_WORKSPACE_CONFIG':':4096:8'}),patch.object(w,'_control_run',core):
     with self.assertRaises(Boundary):w.run(path)
    self.assertEqual(seen,[(True,False)])
    self.assertEqual((torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled()),(False,True))
    with patch.dict(os.environ,{'CUBLAS_WORKSPACE_CONFIG':':16:8'}),patch.object(w,'_control_run',side_effect=AssertionError('Core forbidden')):
     with self.assertRaises(ValueError):w.run(path)
    with patch.object(torch.cuda,'is_initialized',return_value=True),patch.object(w,'_control_run',side_effect=AssertionError('Core forbidden')):
     with self.assertRaises(ValueError):w.run(path)
   finally:torch.use_deterministic_algorithms(prior[0],warn_only=prior[1])
 def test_second_baseline_drift_rejected_and_output_mismatch_stays_unqualified(self):
  prior=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())
  try:
   torch.use_deterministic_algorithms(False,warn_only=False)
   inputs={'control_deterministic_algorithms':False}
   def result(buffers,outputs):return {'cache_profile':{'prepared_buffers':buffers},'actual_learner_selected_forward_outputs':outputs,'BF16_gradient_geometry_qualified':False}
   with patch.object(b.original,'run_branch',return_value=result({'group':'bytes1'},['scores1'])):
    b.run_branch(None,None,inputs,None,None,{},'baseline0')
   with patch.object(b.original,'run_branch',return_value=result({'group':'wrongbytes'},['scores1'])):
    with self.assertRaises(RuntimeError):b.run_branch(None,None,inputs,None,None,{},'baseline1')
   with patch.object(b.original,'run_branch',return_value=result({'group':'bytes1'},['changed_scores'])):
    out=b.run_branch(None,None,inputs,None,None,{},'whole_cpu_cache')
    self.assertFalse(out['selected_outputs_exact_equal_to_baseline0']);self.assertFalse(out['production_admission']);self.assertFalse(out['cause_isolated'])
   with patch.object(b.original,'run_branch',side_effect=AssertionError('Original forbidden')):
    with self.assertRaises(ValueError):b.run_branch(None,None,inputs,None,None,{},'baseline')
    with self.assertRaises(ValueError):b.run_branch(None,None,{'control_deterministic_algorithms':True},None,None,{},'baseline0')
  finally:torch.use_deterministic_algorithms(prior[0],warn_only=prior[1])
 def test_actual_parent_execute_stops_before_live_resource_actions_both_modes(self):
  cycle=LAB/'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json'
  for deterministic in [False,True]:
   seen=[]
   def stop(manifest,artifact):
    seen.append(manifest)
    self.assertEqual(manifest['comparison_branches'],list(b.BRANCHES))
    self.assertEqual(manifest['control_deterministic_algorithms'],deterministic)
    self.assertFalse(manifest['control_deterministic_warn_only']);self.assertFalse(manifest['cause_isolated'])
    self.assertEqual(manifest['resource_request']['ports'],[29803])
    self.assertEqual(manifest['resource_request']['timeout_seconds'],1800)
    self.assertEqual(manifest['resource_request']['physical_gpu_indices'],list(range(6)))
    workspace=[s for s in manifest['command'] if s.startswith('CUBLAS_WORKSPACE_CONFIG=')]
    self.assertEqual(workspace,['CUBLAS_WORKSPACE_CONFIG=:4096:8'] if deterministic else [])
    self.assertFalse(Path(artifact).exists());raise Boundary()
   args=[str(Path(p.__file__)),'--execute','--id','RESUMBASECACHEREPEATCPUPEER'+('T' if deterministic else 'F'),
    '--parent-packet-sha',p.p.sha(p.PARENT_PACKET),'--first-cycle-receipt',str(cycle),'--first-cycle-receipt-sha',p.p.sha(cycle)]
   if deterministic:args.append('--deterministic-algorithms')
   with patch.object(sys,'argv',args),patch.object(p.c,'live_preflight',stop),patch.object(p.c,'launch_owned',side_effect=AssertionError('Launch forbidden')):
    with self.assertRaises(Boundary):p.main()
   self.assertEqual(len(seen),1)
assert not torch.cuda.is_initialized()
suite=unittest.defaultTestLoader.loadTestsFromTestCase(PeerControlCheck)
r=unittest.TextTestRunner(verbosity=2).run(suite)
assert not torch.cuda.is_initialized()
print('Independent CPU-only checks: CUDA_initialized=False; GPU/HTTP/services/leases=0')
sys.exit(0 if r.wasSuccessful() else 1)
