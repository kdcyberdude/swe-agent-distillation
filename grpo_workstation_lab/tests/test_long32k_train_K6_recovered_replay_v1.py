"""Focused CPU refusal gates for six recoveries; original errors remain visible."""
import ast
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import long32k_train_K6_recovered_replay_binding_v1 as binding
import launch_long32k_train_K6_recovered_attention_failfast_5090_parent_v1 as parent


class RecoveredGroup(unittest.TestCase):
    def fixture(self):
        rows=[{'attempt_index':i,'task_number':19,'instance_id':'rich_4070','arm':'base','seed':seed}
            for i,seed in enumerate(binding.SEEDS)]
        originals=[{**row,'status':'error','Docker_cleanup_verified':True,
            'effective_runner_timeout_seconds':1800,'not_started_due_group_budget':False,
            'failure_counted':True} for row in rows]
        manifest={'id':'LONG32KTRAINK6COLLECT1','optimizer_admission':False,
            'canonical_matched_policy_qualified':False,'episodes':rows}
        group={'kind':'genuine_neutral_TRAIN_K6_collection_v1','status':'six_terminal_attempts_incomplete_capture',
            'task_number':19,'instance_id':'rich_4070','partition':'train','legacy_partition':'development_excluded',
            'planned_attempts':6,'terminal_attempts':6,'episodes':originals,'actual_compactions':0,
            'retry_count':0,'optimizer_admission':False,'canonical_matched_policy_qualified':False,
            'failure_attempts_including_unresolved':6}
        contract={'partitions':{'train':[{'tasks':[{'instance_id':'rich_4070'}]}]}}
        legacy={'excluded_development_ids':['rich_4070']}
        return manifest,group,contract,legacy

    def snapshot(self):
        return {'kind':binding.SNAPSHOT_KIND,'root_authorized_once':True,
            'original_group_result':{'path':str(binding.DIRECTORY/'result.json'),'sha256':'a'*64},
            'attempt_recoveries':[{'attempt_index':i,'path':str(LAB/'reports'/('actual-recovery-%d.json'%i)),
                'sha256':'b'*64} for i in range(6)]}

    def report(self):
        original=self.fixture()[1]['episodes'][0]
        run=binding.DIRECTORY/'group/attempt_00_seed_2026100310'
        report={'kind':'long32k_train_K6_terminal_capture_CPU_recovery_v1',
            'status':'original_terminal_capture_rejoined_CPU_only','attempt_index':0,'seed':binding.SEEDS[0],
            'task_number':19,'instance_id':'rich_4070','partition':'train','legacy_partition':'development_excluded',
            'output_directory':str(run),'original_collection_attempt_result':original,
            'original_collection_status':'error','original_failure_counted':True,'failure_counted':True,
            'original_runner_status':'complete','all_six_original_attempts_still_denominator':True,
            'raw_artifacts_preserved':True,'retry_count':0,'optimizer_admission':False,
            'whole_K6_training_admission':False,'canonical_matched_policy_qualified':False,
            'learning_gain_or_summary_fidelity_qualified':False,
            'original_manifest':{'path':str(binding.recovery.MANIFEST),'sha256':binding.recovery.MANIFEST_SHA},
            'original_raw_artifact_sha256':{str(run/name):'c'*64 for name in binding.RAW_FILES},
            'captured_episode':{'status':'complete','resolved':False},'resolved':False,'reward':0,
            'original_absent_compaction_artifacts':[]}
        return report,original,run

    def test_real_terminal_error_group_accepted_without_status_relabel(self):
        fixture=self.fixture();before=copy.deepcopy(fixture)
        binding.check_group(*fixture);self.assertEqual(fixture,before)
        with self.assertRaises(RuntimeError):binding.previous.check_group(*fixture)
        for key,value in (('status','six_terminal_attempts_complete_capture'),('terminal_attempts',5),
            ('failure_attempts_including_unresolved',0),('retry_count',1),('optimizer_admission',True)):
            values=self.fixture();values[1][key]=value
            with self.assertRaises(RuntimeError):binding.check_group(*values)
        values=self.fixture();values[1]['episodes'][0]['status']='timeout'
        with self.assertRaises(RuntimeError):binding.check_group(*values)
        values=self.fixture();values[0]['episodes'][1]['seed']=binding.SEEDS[0]
        with self.assertRaises(RuntimeError):binding.check_group(*values)

    def test_six_actual_snapshot_specs_required(self):
        binding.check_snapshot(self.snapshot())
        for change in ('missing','reordered','same_path','outside','wrong_group','not_root'):
            value=self.snapshot()
            if change=='missing':value['attempt_recoveries'].pop()
            elif change=='reordered':value['attempt_recoveries'].reverse()
            elif change=='same_path':value['attempt_recoveries'][1]['path']=value['attempt_recoveries'][0]['path']
            elif change=='outside':value['attempt_recoveries'][0]['path']='/tmp/recovery.json'
            elif change=='wrong_group':value['original_group_result']['path']=str(LAB/'reports/group.json')
            else:value['root_authorized_once']=False
            with self.subTest(change=change),self.assertRaises(RuntimeError):binding.check_snapshot(value)

    def test_recovery_cannot_replace_status_failure_reward_or_drop_raw_source(self):
        report,original,run=self.report();before=copy.deepcopy(report)
        binding.check_recovery(0,report,original,run);self.assertEqual(report,before)
        for key,value in (('original_collection_status','complete'),('failure_counted',False),
            ('reward',1),('seed',binding.SEEDS[1]),('optimizer_admission',True)):
            bad=copy.deepcopy(report);bad[key]=value
            with self.assertRaises(RuntimeError):binding.check_recovery(0,bad,original,run)
        bad=copy.deepcopy(report);bad['original_raw_artifact_sha256'].pop(str(run/'actual_tokenizer_calls_v2.jsonl'))
        with self.assertRaises(RuntimeError):binding.check_recovery(0,bad,original,run)
        bad=copy.deepcopy(report);bad['original_raw_artifact_sha256'][str(run/'context_events.jsonl')]=None
        with self.assertRaises(RuntimeError):binding.check_recovery(0,bad,original,run)

    def test_reads_cannot_overwrite_previously_pinned_bytes(self):
        path=Path(binding.__file__);tree=ast.parse(path.read_text())
        freeze=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='freeze')
        nodes=[node for node in freeze.body if isinstance(node,ast.FunctionDef) and node.name in ('read','rows')]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);artifact=root/'captured.json';artifact.write_text('{"value":1}\n')
            scope={'ROOT':root,'Path':Path,'require':binding.require,'sha':binding.sha,'json':json,'sources':{}}
            exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
            scope['read'](artifact);pinned=scope['sources'].copy();artifact.write_text('{"value":2}\n')
            for name in ('read','rows'):
                with self.assertRaises(RuntimeError):scope[name](artifact)
            self.assertEqual(scope['sources'],pinned)

    def test_all_action_extraction_unchanged_and_full_compaction_rebound_required(self):
        old=ast.parse(Path(binding.previous.__file__).read_text());new=ast.parse(Path(binding.__file__).read_text())
        def action_loop(tree):
            return next(node for node in ast.walk(tree) if isinstance(node,ast.For)
                and ast.dump(node.target,include_attributes=False)==ast.dump(ast.parse('for call, segment in pairs: pass').body[0].target,include_attributes=False))
        self.assertEqual(ast.dump(action_loop(old),include_attributes=False),ast.dump(action_loop(new),include_attributes=False))
        source=Path(binding.__file__).read_text()
        self.assertIn('rebound.update(recovery.frozen.compaction_evidence(run))',source)
        self.assertIn('require(receipt==rebound',source)
        self.assertIn("require(report['recovery_source_sha256']==recovery_sources",source)

    def test_parent_default_dry_and_missing_actual_receipts_never_launch(self):
        with (patch.object(parent,'build') as build,patch.object(parent,'cleanup_gate') as cleanup,
            patch.object(parent.parallel.parent,'launch_owned') as launch):
            with redirect_stdout(io.StringIO()) as output:parent.main([])
            value=json.loads(output.getvalue());self.assertFalse(value['launch_admitted'])
            self.assertIsNone(value['actual_timeout_seconds'])
            with self.assertRaises(RuntimeError):parent.main(['--execute'])
            build.assert_not_called();cleanup.assert_not_called();launch.assert_not_called()
        self.assertIs(parent.cleanup_gate,parent.previous.cleanup_gate)


if __name__=='__main__':unittest.main()
