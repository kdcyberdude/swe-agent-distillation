"""Stdlib refusal checks; execute frozen guard ASTs without CUDA/framework imports."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(2026100310, 2026100316))


def guards(path, names):
    tree = ast.parse(path.read_text())
    subset = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    scope = {'SEEDS': SEEDS, 'require': lambda value, message: None if value else (_ for _ in ()).throw(ValueError(message))}
    import math
    scope['math'] = math
    exec(compile(subset, str(path), 'exec'), scope)
    return scope


class RefusalChecks(unittest.TestCase):
    def setUp(self):
        self.group_guard = guards(LAB/'adapters/long32k_train_K6_replay_binding_v1.py', {'check_group'})['check_group']
        self.budget_guard = guards(LAB/'adapters/long32k_train_K6_attention_two_arm_world3_5090_replay_v1.py', {'check_budget'})['check_budget']
        self.manifest = {'id':'LONG32KTRAINK6COLLECT1','optimizer_admission':False,'canonical_matched_policy_qualified':False,
            'episodes':[{'task_number':19,'instance_id':'rich_4070','arm':'base','seed':seed} for seed in SEEDS]}
        receipts = [{'attempt_index':index,'seed':seed,'status':'complete','resolved':index%2==0,
            'Docker_cleanup_verified':True,'independent_original_task_reset_verified':True,
            'effective_runner_timeout_seconds':1800,'not_started_due_group_budget':False,
            'actual_compactions':1 if index==0 else 0} for index,seed in enumerate(SEEDS)]
        self.completed = {'kind':'genuine_neutral_TRAIN_K6_collection_v1','status':'six_terminal_attempts_complete_capture',
            'task_number':19,'instance_id':'rich_4070','partition':'train','legacy_partition':'development_excluded',
            'planned_attempts':6,'terminal_attempts':6,'episodes':receipts,'actual_compactions':1,'retry_count':0,
            'optimizer_admission':False,'canonical_matched_policy_qualified':False,'failure_attempts_including_unresolved':3}
        self.contract = {'partitions':{'train':[{'tasks':[{'instance_id':'rich_4070'}]}], 'validation':[],'test':[]}}
        self.legacy = {'excluded_development_ids':['rich_4070']}

    def check(self): return self.group_guard(self.manifest,self.completed,self.contract,self.legacy)

    def test_all6_outcomes_and_zero_summary_episodes_retained(self):
        self.check()
        self.assertEqual([x['resolved'] for x in self.completed['episodes']], [True,False,True,False,True,False])
        self.assertEqual(sum(x['actual_compactions']==0 for x in self.completed['episodes']),5)

    def test_incomplete_missing_or_changed_attempt_refused(self):
        baseline=copy.deepcopy(self.completed)
        for modify in [lambda x:x.update(status='six_terminal_attempts_incomplete_capture'),
                       lambda x:x['episodes'].pop(), lambda x:x['episodes'][4].update(seed=SEEDS[0]),
                       lambda x:x['episodes'][1].update(effective_runner_timeout_seconds=1799)]:
            self.completed=copy.deepcopy(baseline);modify(self.completed)
            with self.assertRaises(ValueError):self.check()

    def test_zero_compaction_or_validation_role_refused(self):
        self.completed['actual_compactions']=0
        with self.assertRaises(ValueError):self.check()
        self.completed['actual_compactions']=1
        self.contract['partitions']={'train':[], 'validation':[{'tasks':[{'instance_id':'rich_4070'}]}]}
        with self.assertRaises(ValueError):self.check()

    def test_absent_zero_summary_files_retained_but_positive_summary_refused(self):
        source=LAB/'adapters/long32k_train_K6_replay_binding_v1.py'
        scope=guards(source, {'optional_zero_summary_rows'})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); scope.update(ROOT=root,Path=Path,json=json,
                sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest())
            pins,missing={},{}
            path=root/'context_events.jsonl'
            function=scope['optional_zero_summary_rows']
            self.assertEqual(function(path,True,pins,missing),[])
            self.assertEqual(pins,{})
            self.assertEqual(list(missing),['context_events.jsonl'])
            with self.assertRaises(ValueError):function(path,False,{}, {})
            path.write_text('{"event":"compaction"}\n')
            self.assertEqual(function(path,False,pins,{}),[{'event':'compaction'}])
            self.assertEqual(pins['context_events.jsonl'],hashlib.sha256(path.read_bytes()).hexdigest())

    def test_budget_binds_actual_all_postcompaction_counts_without_shrink(self):
        evidence={'postcompaction_calls':9,'postcompaction_actions':111,'postcompaction_combined_tokens_sum':200000,
                  'postcompaction_combined_tokens_squared_sum':5000000000,'postcompaction_head_chunks128':9,
                  'postcompaction_max_combined_tokens':32768}
        budget={'kind':'root_actual_count_based_postcompaction_replay_budget_v1','root_authorized':True,
                'actual_evidence_sha256':'actual',**evidence,'arms':2,'model_loads':1,
                'no_action_scope_reduction':True,'admitted_timeout_seconds':3600,'estimated_work_seconds':3000.}
        request={'timeout_seconds':3600}
        self.budget_guard(budget,evidence,'actual',request)
        for key,value in [('postcompaction_actions',110),('root_authorized',False),('actual_evidence_sha256',None),
                          ('no_action_scope_reduction',False),('estimated_work_seconds',float('nan')),
                          ('estimated_work_seconds',3601.)]:
            changed={**budget,key:value}
            with self.assertRaises(ValueError):self.budget_guard(changed,evidence,'actual',request)

    def test_forward_loader_and_selected_head_math_equal_frozen_donor_AST(self):
        old=ast.parse((LAB/'adapters/long32k_summary_attention_two_arm_world3_replay_v1.py').read_text())
        new=ast.parse((LAB/'adapters/long32k_train_K6_attention_two_arm_world3_5090_replay_v1.py').read_text())
        def calls(tree,name):
            return [ast.dump(node,include_attributes=False) for node in ast.walk(tree)
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr==name]
        for operation in ('make_policy','init_policy','selected_logprobs'):
            self.assertEqual(calls(old,operation),calls(new,operation))
        self.assertIn("controls = previous._scope['controls']", (LAB/'adapters/long32k_train_K6_attention_two_arm_world3_5090_replay_v1.py').read_text())


if __name__=='__main__':unittest.main()
