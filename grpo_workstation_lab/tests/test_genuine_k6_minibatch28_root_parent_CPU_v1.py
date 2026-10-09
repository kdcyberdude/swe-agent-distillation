"""Default dry bindings and user-scope gate before any live branch launch."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'grpo_workstation_lab/orchestration'))
import launch_genuine_K6_minibatch28_parent_v1 as update


class Parent(unittest.TestCase):
 def test_scope_authorization_failure_precedes_live_or_prerequisite_actions(self):
  with patch.object(update,'backward_gate',side_effect=AssertionError('capacity gate reached')),patch.object(update,'independent_review',side_effect=AssertionError('review gate reached')),patch.object(update.c,'live_preflight',side_effect=AssertionError('live resources reached')),patch.object(update.c,'launch_owned',side_effect=AssertionError('GPU launch reached')),patch.object(sys,'argv',['entry','--execute']):
   with self.assertRaisesRegex(ValueError,'Explicit user choice'):update.main()



if __name__=='__main__':unittest.main()
