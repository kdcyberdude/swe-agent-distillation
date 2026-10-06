"""Focused CPU checks of the three dispatch phases and raw paired pilot gates."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/'grpo_workstation_lab/orchestration'),str(R/'grpo_workstation_lab/adapters')]
import launch_postupdate27_parallel_parent_v1 as parent
import postupdate27_pair_entry_v1 as pair


class Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.entries,cls.pins=parent.sources_and_entries()

    def test_exact_phase_resources_and_parallel_same_seed_pairs(self):
        actors=parent.manifests_for('actors',self.entries,self.pins)
        self.assertEqual([m['resource_request']['ports'] for m in actors],[[8026],[8027]])
        self.assertEqual([m['resource_request']['physical_gpu_indices'] for m in actors],[[0,1,5],[2,3,4]])
        self.assertEqual(sum(m['resource_request']['host_ram_peak_gib_estimate'] for m in actors),160)
        probes=parent.manifests_for('sync',self.entries,self.pins)
        self.assertEqual(sum(m['resource_request']['host_ram_peak_gib_estimate'] for m in probes),4)
        pairs=parent.manifests_for('pairs',self.entries,self.pins,{'adapter_tensor_sha256':'a'*64})
        self.assertEqual(sum(m['resource_request']['host_ram_peak_gib_estimate'] for m in pairs),24)
        for manifest, task, arms in zip(pairs,(1,78),(('base','candidate'),('candidate','base'))):
            self.assertEqual(tuple(row['arm'] for row in manifest['pair_commands']),arms)
            self.assertEqual({row['task_number'] for row in manifest['pair_commands']},{task})
            self.assertEqual(len({row['seed'] for row in manifest['pair_commands']}),1)
            for row in manifest['pair_commands']:
                args=row['argv'];self.assertEqual(args[args.index('--context')+1],'32768')
                self.assertRegex(Path(args[args.index('--output-dir')+1]).name,r'^attempt_\d{2}_seed_\d+$')
                self.assertNotIn('__ACTUAL_EXPORTED_ADAPTER_TENSOR_SHA256__',args)

    def test_default_dry_does_not_require_export_or_external_actions(self):
        for stage in ('actors','sync','pairs'):
            with patch.object(parent,'sources_and_entries',return_value=(self.entries,self.pins)),patch.object(parent,'actual_export_gate',side_effect=AssertionError('actual export called')),patch.object(parent,'resource_preflight',side_effect=AssertionError('external preflight called')),patch.object(parent,'launch',side_effect=AssertionError('launch called')),patch.object(sys,'argv',['entry','--stage',stage]),contextlib.redirect_stdout(io.StringIO()) as output:
                parent.main()
            row=json.loads(output.getvalue());self.assertEqual(row['status'],'CPU_default_dry_no_actions');self.assertFalse(row['runtime_admission']);self.assertEqual(len(row['manifests']),2)

    def test_execute_missing_export_fails_before_source_or_lease_mutations(self):
        with patch.object(parent,'sources_and_entries',return_value=(self.entries,self.pins)),patch.object(parent.parent,'checked',return_value={'CUDA_initialized':False,'CPU_checks_status':'pass','source_sha256':{}}),patch.object(parent.parent,'verify_pins'),patch.object(parent.p,'sha',return_value='f'*64),patch.object(parent,'actual_export_gate',side_effect=FileNotFoundError('actual export absent')),patch.object(parent,'resource_preflight',side_effect=AssertionError('external preflight called')),patch.object(parent,'launch',side_effect=AssertionError('launch called')),patch.object(sys,'argv',['entry','--execute','--packet-sha','f'*64]):
            with self.assertRaises(FileNotFoundError):parent.main()

    def test_complete_pair_raw_HTTP_alias_compactor_and_score_tamper_checks(self):
        from hashlib import sha256
        with tempfile.TemporaryDirectory(prefix='grpo-postupdate27-pair-CPU-') as temporary:
            out=Path(temporary);config=out/'server_config.json';config.write_text('{}')
            controls=SimpleNamespace(MODEL='base-model',ALIAS='adapter-model')
            probe=SimpleNamespace(controls=controls,join=lambda *args:{'CPU_fixture_only':True})
            m={'server_config_sha256':parent.p.sha(config),'adapter_tensor_sha256':'a'*64,'base_url':'http://127.0.0.1:8026/v1'}
            row={'arm':'candidate','instance_id':'rich_3471','task_number':1,'seed':2026100200,'argv':[]}
            result={'status':'complete','instance_id':'rich_3471','model':'base-model','policy_base':'base-model','policy_version':'engineering26-p1','served_model_alias':'adapter-model','summary_model_alias':'base-model','context_window':32768,'max_output_tokens_per_call':2048,'max_steps':24,'tool_timeout_seconds':60,'capture_training_data':True,'harness':'mini-swe-agent','history_mode':'summary','server_config_sha256':m['server_config_sha256'],'sampling':{'temperature':1.,'top_p':1.,'seed':row['seed']},'verification':{'resolved':False},'grader_version':'CPU-fixture','grader_image_id':'CPU-fixture','model_calls':1,'policy_checkpoint':'a'*64,'rollout_id':'CPU-only'}
            (out/'result.json').write_text(json.dumps(result))
            calls=[]
            for kind,model in (('agent','adapter-model'),('frozen_compactor','base-model')):
                body=json.dumps({'model':model,'seed':row['seed'],'max_tokens':2,'include_reasoning':True});response=json.dumps({'id':'CPU-only-'+kind})
                calls.append({'origin':'actual_loopback_HTTP','http_status':200,'method':'POST','request_kind':kind,'request_body_utf8':body,'response_body_utf8':response,'request_body_sha256':sha256(body.encode()).hexdigest(),'response_body_sha256':sha256(response.encode()).hexdigest(),'proxy_upstream_endpoint':m['base_url'],'url':'http://127.0.0.1:9000/v1/chat/completions'})
            def write_calls():(out/'actual_http_calls.jsonl').write_text(''.join(json.dumps(call)+'\n' for call in calls))
            write_calls();learning={'selected_logprobs':[-2.],'completion_token_ids':[3],'prompt_token_ids':[2],'policy_version':'engineering26-p1','served_model':'adapter-model'}
            (out/'training_calls.jsonl').write_text(json.dumps(learning)+'\n')
            checked=pair.validate_episode(row,out,m,probe);self.assertFalse(checked['learning_gain_or_density_equivalence_qualified']);self.assertEqual(checked['actual_HTTP_requests'],2)
            bad=json.loads(calls[1]['request_body_utf8']);bad['model']='adapter-model';calls[1]['request_body_utf8']=json.dumps(bad);calls[1]['request_body_sha256']=sha256(calls[1]['request_body_utf8'].encode()).hexdigest();write_calls()
            with self.assertRaises(RuntimeError):pair.validate_episode(row,out,m,probe)


if __name__=='__main__':unittest.main()
