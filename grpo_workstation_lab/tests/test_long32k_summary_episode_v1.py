"""Fresh episode namespace, capture port, and raw no-compaction bridge checks."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_long32k_summary_episode_parent_v1 as root
import long32k_summary_capture_runner_v1 as capture
import long32k_summary_episode_entry_v1 as entry

class Episode(unittest.TestCase):
    def test_actual_manifest_identity(self):
        c,m,pins=root.build();self.assertEqual(m['id'],'LONG32KSUMMARYEPISODE1')
        self.assertEqual(m['unit'],'grpo-lab-long32ksummaryepisode1.service')
        self.assertEqual(Path(m['resource_request']['artifact_root']),root.O)
        self.assertEqual(m['command'][-1],str(root.O/'manifest.json'))
        self.assertEqual(m['resource_request']['uses_live_service'],root.actors.actor.UNIT)
        self.assertEqual(m['resource_request']['docker_slots'],1)
        self.assertEqual(m['episode_timeout_seconds'],1800)
        self.assertTrue(m['validation_only_never_optimizer_input']);self.assertFalse(m['optimizer_admission'])
    def test_port_and_baseline_binding(self):
        row=root.episode();args=row['argv']
        with patch.dict(os.environ,row['required_environment']):
            capture.bind(args);self.assertEqual(capture.frozen.capture2.EXPECTED_SERVICE_URL,root.episode()['required_environment']['GRPO_LAB_K6_EXPECTED_BASE_URL'])
            bad=list(args);bad[bad.index('--base-url')+1]='http://127.0.0.1:8023/v1'
            with self.assertRaises(ValueError):capture.bind(bad)
            bad=list(args);bad[bad.index('--served-model-alias')+1]=capture.frozen.controls.ALIAS
            with self.assertRaises(ValueError):capture.bind(bad)
    def test_unchanged_join_and_bound_only_validator(self):
        self.assertEqual(entry.native_join.__code__,entry.frozen_probe.join.__code__)
        self.assertIs(entry.native_join.__globals__['actor'],root.actors.actor)
        self.assertEqual(entry._validate.__code__.co_code,entry.frozen_pair.validate_episode.__code__.co_code)
        self.assertEqual(entry._validate.__code__.co_consts,tuple(64 if v==24 else v for v in entry.frozen_pair.validate_episode.__code__.co_consts))
    def test_actual_raw_segment_bridge_no_compaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);checkpoint='base-checkpoint';rollout='validation-only'
            common={'task_id':'fastapi_14349','rollout_id':rollout,'policy_version':'base',
                'policy_base':capture.frozen.controls.MODEL,'policy_precision':'quantized','checkpoint_id':checkpoint,
                'segment_index':0,'request_kind':'agent'}
            request={**common,'temperature':1,'top_p':1,'input_token_ids':[2,3],'input_tokens':2}
            call={**common,'training_eligible':True,'sampling':{'top_k':0},'prompt_token_ids':[2,3],
                'completion_token_ids':[4],'selected_logprobs':[-.2]}
            (d/'context_requests.jsonl').write_text(json.dumps(request)+'\n')
            (d/'training_calls.jsonl').write_text(json.dumps(call)+'\n')
            (d/'result.json').write_text(json.dumps({'policy_checkpoint':checkpoint,'instance_id':'fastapi_14349','rollout_id':rollout}))
            (d/'trajectory.json').write_text(json.dumps({'messages':[{'role':'system','content':'s'},{'role':'user','content':'task'}]}))
            proof=entry.compaction_evidence(d)
            self.assertEqual(proof['actual_compactions'],0);self.assertEqual(proof['captured_resum_segment_indices'],[0])
            self.assertFalse(proof['canonical_matched_policy_qualified'])
            self.assertEqual(proof['strict_postcompaction_all_action_learner_gate'],'pending_actual_factory25_replay')

if __name__=='__main__':unittest.main()
