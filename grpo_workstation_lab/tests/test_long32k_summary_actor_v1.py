"""Focused fresh namespace and unchanged actor geometry checks; no live actions."""
import os
from pathlib import Path
import sys
import unittest
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import long32k_summary_actor_v1 as a
import postupdate27_actor_launcher_v2 as old
import launch_long32k_summary_actor_parent_v1 as root

class Namespace(unittest.TestCase):
    def test_math_argv(self):
        expected=old.argv();expected[expected.index('--port')+1]='8028'
        self.assertEqual(a.argv(),expected)
        self.assertEqual(a.UNIT,'grpo-lab-long32ksummaryactor1.service')
        self.assertEqual(a.ARTIFACT,G/'experiments/LONG32KSUMMARYACTOR1')
    def test_private_scope(self):
        env=a.launch_env({});self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0,1,5')
        for key in ('GRPO_LAB_CAPTURE_DIR','GRPO_LAB_V2_IMPORT_DIR','GRPO_LAB_V2_RESIDENT_DIR'):
            self.assertTrue(env[key].startswith(str(a.ARTIFACT)+'/'))
        self.assertEqual(env['TMPDIR'],str(a.TMP));self.assertEqual(env['VLLM_RPC_BASE_PATH'],str(a.TMP))
        self.assertNotIn('POSTUPDATEACTOR27V1',str(env));a.check_tmp_path()
        site=(a.SITE/'sitecustomize.py').read_text()
        self.assertIn('experiments/LONG32KSUMMARYACTOR1',site)
        self.assertNotIn('POSTUPDATEACTOR27V1',site)
    def test_actual_manifest_identity(self):
        c={'actor':{'id':a.EXPERIMENT_ID,'unit':a.UNIT,'root_command':['fresh']}}
        m=root.manifest(c,{'proof':'pin'})
        self.assertEqual(m['id'],a.EXPERIMENT_ID);self.assertEqual(m['unit'],a.UNIT)
        self.assertEqual(m['command'],['fresh']);self.assertEqual(m['resource_request']['ports'],[8028])
        self.assertEqual(m['resource_request']['physical_gpu_indices'],[0,1,5])
        self.assertEqual(Path(m['resource_request']['artifact_root']),a.ARTIFACT)
        self.assertEqual(m['resource_request']['timeout_seconds'],7200)

if __name__=='__main__':unittest.main()
