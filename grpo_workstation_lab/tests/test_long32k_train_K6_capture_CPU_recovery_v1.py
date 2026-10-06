"""CPU recovery must preserve failures and never invoke a live service gate."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import long32k_train_K6_capture_CPU_recovery_v1 as recovery


class Recovery(unittest.TestCase):
    def fixture(self):
        run=recovery.MANIFEST.parent/'group/attempt_00_seed_2026100310'
        identity={'attempt_index':0,'task_number':19,'instance_id':'rich_4070','seed':2026100310}
        row={**identity,'arm':'base'}
        original={**identity,'status':'error','error_type':'ValueError',
            'error':'HTTP/native terminal reason mismatch','raw_artifacts_preserved':True,
            'output_directory':str(run),'not_started_due_group_budget':False,
            'effective_runner_timeout_seconds':1800,'Docker_cleanup_verified':True,
            'actual_runner_wall_seconds':1749.0,'failure_counted':True}
        raw={'status':'complete','instance_id':'rich_4070','max_steps':128,
            'compaction_threshold':24576,'summary_max_tokens':2048,'context_window':32768,
            'sampling':{'seed':2026100310},'verification':{'resolved':False},
            'snapshot_head':'snapshot','base_commit':'base','grader_version':'version','grader_image_id':'image'}
        cleanup={'reconciled':True,'owned_after':[]}
        bound={'configured_runner_timeout_seconds':1800,'effective_runner_timeout_seconds':1800,
            'partial_attempt_due_to_group_budget_permitted':False}
        wall={'effective_runner_timeout_seconds':1800,'actual_runner_wall_seconds':1749.0}
        return [0,row,run,original,raw,cleanup,bound,wall]

    def test_exact_original_terminal_gate(self):
        recovery.terminal_gate(*self.fixture())
        for index,key,value in ((3,'status','timeout'),(3,'error','unrelated error'),
            (3,'error_type','TimeoutError'),(3,'failure_counted',False),
            (3,'seed',2026100311),(3,'not_started_due_group_budget',True),
            (3,'Docker_cleanup_verified',False),(4,'status','running'),
            (4,'max_steps',24),(4,'compaction_threshold',24575),
            (4,'summary_max_tokens',1024),(5,'reconciled',False),
            (5,'owned_after',['live-container']),(6,'effective_runner_timeout_seconds',1799),
            (6,'partial_attempt_due_to_group_budget_permitted',True),
            (7,'actual_runner_wall_seconds',1750)):
            with self.subTest(key=key,value=value):
                fixture=self.fixture();fixture[index][key]=value
                with self.assertRaises(RuntimeError):recovery.terminal_gate(*fixture)
        complete=self.fixture();complete[3].update(status='complete',failure_counted=True)
        recovery.terminal_gate(*complete)
        complete[4]['verification']['resolved']=True;complete[3]['failure_counted']=False
        recovery.terminal_gate(*complete)

    def test_private_join_reuses_frozen_all_PP_bytecode_and_reviewed_binder(self):
        self.assertEqual(recovery.native_join.__code__,recovery.frozen.native_join.__code__)
        self.assertIs(recovery.native_join.__globals__['actor'],recovery.frozen.actor)
        self.assertIs(recovery.native_join.__globals__['bind_captured_completion'],
            recovery.binding.bind_captured_completion)
        self.assertIs(recovery.Probe.join,recovery.native_join)
        self.assertNotIn('service_gate',recovery.native_join.__code__.co_names)
        self.assertIs(recovery.frozen.previous._validate,recovery.frozen.previous.previous._validate)
        self.assertIn(128,recovery.frozen.previous._validate.__code__.co_consts)
        self.assertIsNot(recovery.frozen.native_join.__globals__['bind_captured_completion'],
            recovery.binding.bind_captured_completion)

    def test_default_dry_and_invalid_output_do_not_validate_or_write(self):
        with patch.object(recovery,'recover') as recover,patch.object(recovery.p,'create') as create:
            with redirect_stdout(io.StringIO()) as output:recovery.main([])
            self.assertIn('"actual_validation_executed": false',output.getvalue())
            for argv in (['--attempt','0'],['--output',str(LAB/'reports/unused.json')],
                ['--attempt','0','--output',str(recovery.MANIFEST)],
                ['--attempt','0','--output',str(LAB/'reports/long32k_train_K6_group_v2_CPU_candidate.json')]):
                with self.assertRaises(RuntimeError):recovery.main(argv)
            recover.assert_not_called();create.assert_not_called()

    def test_invalid_attempt_never_reads_manifest(self):
        with patch.object(recovery.p,'sha') as sha:
            for index in (-1,6,True):
                with self.assertRaises(RuntimeError):recovery.recover(index)
            sha.assert_not_called()

    def test_missing_compaction_artifacts_require_zero_summary_all_sources(self):
        raw={'context_management':{'summary_count':0}}
        captured={'actual_compactions':0,'raw_frozen_compactor_calls':0,
            'raw_to_acting_API_projection_proof':{'projection_records':0},
            'actual_HTTP_raw_and_all3PP_joins':[{'request_kind':'agent'}]}
        recovery.absent_compaction_gate(raw,captured,list(recovery.OPTIONAL_COMPACTION_FILES))
        for key in ('actual_compactions','raw_frozen_compactor_calls'):
            with self.assertRaises(RuntimeError):
                recovery.absent_compaction_gate(raw,{**captured,key:1},['context_events.jsonl'])
        for bad in ({**captured,'raw_to_acting_API_projection_proof':{'projection_records':1}},
            {**captured,'actual_HTTP_raw_and_all3PP_joins':[{'request_kind':'frozen_compactor'}]}):
            with self.assertRaises(RuntimeError):recovery.absent_compaction_gate(raw,bad,['context_events.jsonl'])
        with self.assertRaises(RuntimeError):
            recovery.absent_compaction_gate({'context_management':{'summary_count':1}},captured,['context_events.jsonl'])
        with self.assertRaises(RuntimeError):
            recovery.absent_compaction_gate(raw,captured,['actual_tokenizer_calls_v2.jsonl'])


if __name__=='__main__':unittest.main()
