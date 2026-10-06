"""Default dry bindings and user-scope gate before any live branch launch."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'grpo_workstation_lab/orchestration'))
import launch_genuine_K6_minibatch28_parent_v1 as update
import launch_genuine_K6_minibatch28_restore_parent_v1 as restore


class Parent(unittest.TestCase):
 def test_scope_authorization_failure_precedes_live_or_prerequisite_actions(self):
  with patch.object(update,'backward_gate',side_effect=AssertionError('capacity gate reached')),patch.object(update,'independent_review',side_effect=AssertionError('review gate reached')),patch.object(update.c,'live_preflight',side_effect=AssertionError('live resources reached')),patch.object(update.c,'launch_owned',side_effect=AssertionError('GPU launch reached')),patch.object(sys,'argv',['entry','--execute']):
   with self.assertRaisesRegex(RuntimeError,'Explicit user choice'):update.main()

 def test_exact_conditional_update_and_restore_namespace_runtime_and_source(self):
  manifest,packet,template,worker=update.build(SimpleNamespace(execute=False))
  self.assertEqual(manifest['id'],'K6MINIBATCHENGINEERINGUPDATE28A')
  self.assertEqual(manifest['resource_request']['ports'],[29772])
  self.assertEqual(manifest['resource_request']['timeout_seconds'],1800)
  self.assertEqual(packet['runtime_contract']['selected_actions'],1867)
  self.assertEqual(packet['runtime_contract']['selected_segments'],6)
  self.assertEqual(packet['runtime_contract']['original_prepared_actions'],44754)
  self.assertEqual(template['admission_registry_template']['kind'],'genuine_K6_minibatch_engineering_admissions_v28')
  self.assertEqual(template['execution_review_template']['kind'],'genuine_K6_minibatch_engineering_update_v28_review')
  self.assertEqual(set(template['execution_review_template']['prerequisite_sha256']),{'tiled_cuda','backward32k','resources','engineering_decision','genuine_behavior_provenance','minibatch_sampling'})
  resume=restore.build(require_actual=False)
  self.assertEqual(resume['id'],'K6MINIBATCHENGINEERINGRESTOREONLY28')
  self.assertEqual(resume['update_dir'],str(update.O/'updated'))
  self.assertEqual(resume['resource_request']['ports'],[29773])
  self.assertEqual(resume['optimizer_steps'],0)
  self.assertFalse(resume['optimizer_admission'])
  self.assertEqual(resume['resource_request']['physical_gpu_indices'],list(range(6)))


if __name__=='__main__':unittest.main()
