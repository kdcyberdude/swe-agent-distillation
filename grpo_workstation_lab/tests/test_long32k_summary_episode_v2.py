"""Focused identity/bounds and unchanged capture checks; no runtime actions."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_long32k_summary_episode_parent_v2 as root
import long32k_summary_capture_runner_v2 as capture
import long32k_summary_episode_entry_v2 as entry

class Episode(unittest.TestCase):
    def test_only_prespecified_identity_steps_and_time_change(self):
        old=root.previous.episode();row=root.episode();a=old['argv'];b=row['argv']
        changed=[(x,y) for x,y in zip(a,b) if x!=y]
        self.assertEqual(changed,[(str(G/'adapters/long32k_summary_capture_runner_v1.py'),str(G/'adapters/long32k_summary_capture_runner_v2.py')),
            (str(root.previous.O/'base/attempt_00_seed_2026100302'),str(root.O/'base/attempt_01_seed_2026100302')),('64','128')])
        self.assertEqual({k:v for k,v in old.items() if k!='argv'},{k:v for k,v in row.items() if k!='argv'})
        c,m,pins=root.build();req=m['resource_request']
        self.assertEqual(m['id'],entry.ID);self.assertEqual(m['unit'],entry.UNIT)
        self.assertEqual(m['episode_timeout_seconds'],3600);self.assertEqual(m['cleanup_timeout_seconds'],120)
        self.assertEqual(req['timeout_seconds'],3720);self.assertEqual(req['timeout_stop_seconds'],120)
        self.assertEqual((req['host_ram_peak_gib_estimate'],req['cpu_threads'],req['docker_slots']),(12,4,1))
        self.assertEqual(req['uses_live_service'],root.actors.actor.UNIT)
        self.assertFalse(m['canonical_matched_policy_qualified']);self.assertFalse(m['optimizer_admission'])
        self.assertEqual(m['command'][-1],str(root.O/'manifest.json'))
        self.assertTrue(all('grpo_workstation_lab/'+x in pins for x in root.NEW))
    def test_new_attempt_gate_and_capture_math_reuse(self):
        row=root.episode();args=row['argv']
        with patch.dict(os.environ,row['required_environment']):
            capture.bind(args)
            for key,value in (('--max-steps','64'),('--output-dir',str(root.previous.O/'base/attempt_00_seed_2026100302')),
                ('--compaction-threshold','12000'),('--base-url','http://127.0.0.1:8023/v1')):
                bad=list(args);bad[bad.index(key)+1]=value
                with self.assertRaises(ValueError):capture.bind(bad)
        self.assertEqual(capture._bound.__code__.co_code,capture.previous.bind.__code__.co_code)
        self.assertEqual(entry._validate.__code__.co_code,entry.previous._validate.__code__.co_code)
        self.assertEqual(entry._validate.__code__.co_consts,tuple(128 if x==64 else x for x in entry.previous._validate.__code__.co_consts))
        self.assertIs(entry.native_join,entry.previous.native_join)
        self.assertEqual(entry.compaction_evidence.__code__,entry.previous.compaction_evidence.__code__)
        self.assertEqual(entry.main.__code__.co_code,entry.previous.main.__code__.co_code)
        self.assertEqual(entry.main.__code__.co_consts,tuple(3600 if x==1800 else 'base/attempt_01_seed_2026100302' if x=='base/attempt_00_seed_2026100302' else x for x in entry.previous.main.__code__.co_consts))
    def test_original_warm_actor_exact_owner_gate(self):
        owner={'main_pid':484296,'main_start_ticks':5103680,'invocation_id':'3905fb0e15904a43b2c3866684346aee'}
        with patch.object(root.previous.actors,'selected_snapshot',return_value=(owner,{'workers':[]})):
            self.assertEqual(root.selected_snapshot({})[0],owner)
        for key,value in (('main_pid',484297),('main_start_ticks',5103681),('invocation_id','changed')):
            bad={**owner,key:value}
            with patch.object(root.previous.actors,'selected_snapshot',return_value=(bad,{'workers':[]})):
                with self.assertRaises(RuntimeError):root.selected_snapshot({})

if __name__=='__main__':unittest.main()
