"""Routine V2 namespace and missing-directory regression checks; CPU only."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest
from unittest.mock import patch
import torch
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0,str(LAB/'adapters'))
import actor93_eager_diagnostic_launcher_v2 as actor
import actor93_eager_diagnostic_launcher_v1 as old_actor
import actor93_eager_actual_replay_binding_v2 as binder
import actor93_eager_actual_replay_binding_v1 as old_binder
import actor93_eager_actual_native19_world3_replay_v2 as replay
import actor93_eager_actual_native19_world3_replay_v1 as old_replay

class V2Checks(unittest.TestCase):
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())
    def test_every_private_directory_required_and_missing_geometry_fails(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'ACTOR93EAGERDIAGV2';out.mkdir(mode=0o700)
            head=out/'head_row_observer';head.mkdir(mode=0o700)
            conf=head/'config.json';value={'unit':actor.UNIT,'output_directory':str(head),'arming_path':str(head/'arm.json'),'geometry_trace_directory':str(out/'geometry_trace')}
            conf.write_text(json.dumps(value));conf.chmod(0o600)
            env={'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG':str(conf),'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256':hashlib.sha256(conf.read_bytes()).hexdigest()}
            with patch.object(actor,'ARTIFACT',out),patch.dict(os.environ,env):
                with self.assertRaises(FileNotFoundError):actor.require_private_directories()
                (out/'geometry_trace').mkdir(mode=0o700);actor.require_private_directories()
                self.assertEqual(actor.required_private_directories(),(out,head,out/'geometry_trace'))
                (out/'geometry_trace').chmod(0o755)
                with self.assertRaisesRegex(RuntimeError,'not private'):actor.require_private_directories()
    def test_exact_math_and_all_owner_paths_new(self):
        self.assertEqual(actor.argv(),old_actor.argv());actor.verify_sources()
        self.assertEqual(actor.EXPERIMENT_ID,'ACTOR93EAGERDIAGV2');self.assertEqual(str(actor.TMP),'/tmp/grpo-e94-u'+str(os.getuid()))
        env={'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG':str(actor.ARTIFACT/'head_row_observer/config.json'),'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256':'CPUfixture'}
        with patch.dict(os.environ,env):
            plan=actor.plan()
        self.assertEqual(plan['artifact_root'],str(actor.ARTIFACT));self.assertEqual(plan['service_unit_required'],actor.UNIT)
        self.assertEqual(plan['private_directories_required_before_execute'],[str(p) for p in actor.required_private_directories()])
        for key,value in plan['environment'].items():
            self.assertNotIn('ACTOR93EAGERDIAGV1',value);self.assertNotIn('activation_site_v1',value)
    def test_bridge_and_replay_exact_frozen_code_and_new_globals(self):
        for name in ('validate_capture','freeze','validate'):
            self.assertIs(getattr(binder,name).__code__,getattr(old_binder,name).__code__)
            self.assertIs(getattr(binder,name).__globals__,binder.__dict__)
        for name in ('preflight','run'):
            self.assertIs(getattr(replay,name).__code__,getattr(old_replay,name).__code__)
            self.assertIs(getattr(replay,name).__globals__,replay.__dict__)
        self.assertIs(replay.binding,binder);self.assertEqual(binder.UNIT,actor.UNIT)
        self.assertEqual(binder.ARTIFACT,actor.ARTIFACT);self.assertEqual(binder.REQUESTS,old_binder.REQUESTS)
        self.assertEqual(replay.IDENT,'ACTOR93EAGERACTUALNATIVE19WORLD3V2')
        self.assertEqual(replay.UNIT,'grpo-lab-actor93eageractualnative19world3v2.service')
        self.assertIs(replay.factory,old_replay.factory)

if __name__=='__main__':unittest.main()
