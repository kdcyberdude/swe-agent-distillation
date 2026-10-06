"""Actual inherited JSON write and observational backward wrapper checks; CPU only."""
import ast, contextlib, inspect, io, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'grpo_workstation_lab/adapters'))
import qatrecomputed_engineering_update_v26 as old
import qatrecomputed_engineering_update_v27 as new
import torch

class Retry(unittest.TestCase):
 def test_actual_facade_exclusive_audit_write(self):
  self.assertIs(old.json,new.json);self.assertFalse(hasattr(new.json,'dump'));self.assertEqual(old.CONTRACT,new.CONTRACT)
  node=next(n for n in ast.walk(ast.parse(inspect.getsource(new.audit_rollout_parity))) if isinstance(n,ast.With) and isinstance(n.items[0].context_expr,ast.Call) and isinstance(n.items[0].context_expr.func,ast.Attribute) and n.items[0].context_expr.func.attr=='open')
  code=compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'actual27_write','exec')
  with tempfile.TemporaryDirectory(prefix='grpo-engineering27-serializer-CPU-') as temp:
   path=Path(temp)/'audit-rank0.json';receipt={'kind':'genuine_K6_engineering_initial_action_audit_rank_v26','raw_segments':[{'current_logprobs':[-1.25],'behavior_logprobs':[-2.],'clamped_ratios':[2.117],'advantage':.2}],'canonical_matched_policy_qualified':False}
   scope={**new.__dict__,'path':path,'receipt':receipt};exec(code,scope)
   self.assertEqual(json.loads(path.read_text()),receipt);self.assertEqual(path.read_text(),json.dumps(receipt,indent=2)+'\n')
   with self.assertRaises(FileExistsError):exec(code,scope)
  state={'rank_state_sha256':{},'applied_prepared_sha256':[]}
  restored=json.loads(new.json.dumps(state));self.assertEqual((restored['rank'],restored['alpha'],restored['base_model']),(32,64,new.BASE.name))
  self.assertFalse(torch.cuda.is_initialized())
 def test_same_objective_runtime_and_original_backward_with_observational_logs(self):
  for name in ('_bound_update','update','ratio_statistics','runtime_contract','require_execution_admission','parallel_segment_schedule'):
   a,b=getattr(old,name),getattr(new,name);self.assertEqual(a.__code__.co_code,b.__code__.co_code,name);self.assertEqual(a.__code__.co_consts,b.__code__.co_consts,name)
  self.assertEqual(new._observational_backward_segment.__code__.co_code,old.backward_segment.__code__.co_code)
  self.assertIs(new._bound_update.__globals__,new.__dict__)
  sentinel=object()
  with patch.object(new,'_observational_backward_segment',return_value=sentinel) as call,patch.object(new.dist,'get_rank',return_value=2),contextlib.redirect_stdout(io.StringIO()) as captured:
   self.assertIs(new.backward_segment('policy','rollout','segment',.5,'cpu'),sentinel)
  call.assert_called_once_with('policy','rollout','segment',.5,'cpu')
  log=json.loads(captured.getvalue());self.assertEqual(log['event'],'engineering_backward_round_complete');self.assertEqual(log['rank'],2);self.assertGreaterEqual(log['elapsed_seconds'],0.)
  self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
