"""Fresh exact actor2 paths, same math and bounded resources; no live actions."""
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1];sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import long32k_summary_actor_v2 as actor
import launch_long32k_summary_actor_parent_v2 as root

class Actor(unittest.TestCase):
    def test_same_math_and_fresh_private_paths(self):
        self.assertEqual(actor.argv(),actor.previous.argv())
        self.assertEqual(actor.UNIT,'grpo-lab-long32ksummaryactor2.service')
        self.assertEqual(actor.ARTIFACT,LAB/'experiments/LONG32KSUMMARYACTOR2')
        self.assertEqual(actor.main.__code__.co_code,actor.previous.main.__code__.co_code)
        env=actor.launch_env({})
        for key in ('GRPO_LAB_CAPTURE_DIR','GRPO_LAB_V2_IMPORT_DIR','GRPO_LAB_V2_RESIDENT_DIR'):
            self.assertTrue(env[key].startswith(str(actor.ARTIFACT)+'/'))
        self.assertEqual(env['TMPDIR'],str(actor.TMP));self.assertEqual(env['VLLM_RPC_BASE_PATH'],str(actor.TMP))
        self.assertIn(str(actor.SITE),env['PYTHONPATH']);self.assertNotIn('LONG32KSUMMARYACTOR1',str(env))
        actor.check_tmp_path()

    def test_source_and_bounds_exact(self):
        _,candidate,pins=root.source_candidate();m=root.manifest(candidate,pins)
        self.assertEqual(candidate['actor']['resources']['timeout_seconds'],21600)
        self.assertEqual(m['resource_request']['timeout_seconds'],21600)
        self.assertEqual(m['resource_request']['physical_gpu_indices'],[0,1,5])
        self.assertEqual((m['resource_request']['host_ram_peak_gib_estimate'],m['resource_request']['cpu_threads']),(80,8))
        self.assertEqual(m['command'][3],str(Path(actor.__file__)))
        self.assertEqual(actor.PINNED_SHA256['grpo_workstation_lab/adapters/long32k_summary_activation_site_v2/sitecustomize.py'],
            root.p.sha(actor.SITE/'sitecustomize.py'))
        self.assertFalse(m['optimizer_admission']);self.assertFalse(m['canonical_matched_policy_qualified'])

if __name__=='__main__':unittest.main()
