"""CPU-only retry-source and exact zero-step restore namespace invariants."""
import inspect,sys,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'grpo_workstation_lab/adapters'))
import k6_engineering_restore_only_v26 as prior
import k6_engineering_restore_only_v27 as restore
import qatrecomputed_engineering_update_v27 as update
import torch

class Restore(unittest.TestCase):
 def test_only_source_import_and_private_restore_namespace_changes(self):
  expected=Path(prior.__file__).read_text().replace('qatrecomputed_engineering_update_v26','qatrecomputed_engineering_update_v27').replace('K6ENGINEERINGRESTOREONLY26','K6ENGINEERINGRESTOREONLY27')
  self.assertEqual(expected,Path(restore.__file__).read_text())
  self.assertEqual(restore.SOURCE_RECORD,update.SOURCE_RECORD)
  self.assertEqual(restore.engineering.CONTRACT,prior.engineering.CONTRACT)
  self.assertEqual(restore.require_engineering_report.__code__.co_code,prior.require_engineering_report.__code__.co_code)
  self.assertEqual(restore.require_engineering_report.__code__.co_consts,prior.require_engineering_report.__code__.co_consts)
  self.assertFalse(torch.cuda.is_initialized())
 def test_exact_restore_run_zero_step_source_and_RNG_guards_retained(self):
  self.assertEqual(restore.run.__code__.co_code,prior.run.__code__.co_code)
  self.assertEqual(restore.run.__code__.co_consts,prior.run.__code__.co_consts)
  self.assertEqual(restore.run.__code__.co_names,tuple('qatrecomputed_engineering_update_v27' if name=='qatrecomputed_engineering_update_v26' else name for name in prior.run.__code__.co_names))
  self.assertEqual(restore.preflight.__code__.co_code,prior.preflight.__code__.co_code)
  expected=tuple('K6ENGINEERINGRESTOREONLY27' if value=='K6ENGINEERINGRESTOREONLY26' else value for value in prior.preflight.__code__.co_consts)
  self.assertEqual(restore.preflight.__code__.co_consts,expected)
  self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
