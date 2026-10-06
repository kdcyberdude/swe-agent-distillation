"""CPU-only counterexample scope and coordinated rank-decision refusal checks."""
import ast
import copy
from pathlib import Path
import unittest

LAB = Path(__file__).resolve().parents[1]


def functions():
    path = LAB/'adapters/long32k_train_K6_attention_failfast_world3_5090_replay_v2.py'
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('classify_candidate','rank_decision')]
    scope = {'require':lambda ok,message:None if ok else (_ for _ in ()).throw(ValueError(message))}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope


class FailFastChecks(unittest.TestCase):
    def setUp(self):
        self.api=functions()
        self.evidence={'postcompaction_case_indices':[4,8,9],'postcompaction_actions':60}
        self.rows=[{'segment_index':index,'action_tokens':20,'parity':{'fixed_gate_passed':True},
            'collective_failing_ranks':[]} for index in (4,8,9)]

    def test_partial_positive_refused_complete_positive_requires_every_action(self):
        with self.assertRaises(ValueError):self.api['classify_candidate'](self.rows[:2],self.evidence)
        result=self.api['classify_candidate'](self.rows,self.evidence)
        self.assertTrue(result['candidate26_postcompaction_subset_qualified'])
        self.assertFalse(result['whole_K6_training_admission'])
        self.rows[-1]['action_tokens']=19
        with self.assertRaises(ValueError):self.api['classify_candidate'](self.rows,self.evidence)

    def test_straddled_threshold_is_collective_negative_preserving_local_pass(self):
        decision=self.api['rank_decision']([0,1,0])
        rows=self.rows[:1];rows[0]['collective_failing_ranks']=decision['failing_ranks']
        outcome=self.api['classify_candidate'](rows,self.evidence)
        self.assertTrue(rows[0]['parity']['fixed_gate_passed'])
        self.assertFalse(outcome['candidate26_postcompaction_subset_qualified'])
        self.assertTrue(outcome['partial_negative_scope'])
        self.assertEqual(outcome['counterexample_failing_ranks'],[1])
        self.assertEqual(outcome['remaining_unscored_postcompaction_actions'],40)

    def test_reordering_or_continuing_after_counterexample_refused(self):
        rows=copy.deepcopy(self.rows);rows[0]['collective_failing_ranks']=[0]
        with self.assertRaises(ValueError):self.api['classify_candidate'](rows,self.evidence)
        with self.assertRaises(ValueError):self.api['classify_candidate']([self.rows[1]],self.evidence)
        decision=self.api['rank_decision']([0,2,1])
        self.assertEqual(decision,{'failing_ranks':[2],'error_ranks':[1]})
        with self.assertRaises(ValueError):self.api['rank_decision']([0,0])

    def test_frozen_model_loader_head_math_calls_and_collective_order_preserved(self):
        old=ast.parse((LAB/'adapters/long32k_train_K6_attention_two_arm_world3_5090_replay_v1.py').read_text())
        new=ast.parse((LAB/'adapters/long32k_train_K6_attention_failfast_world3_5090_replay_v2.py').read_text())
        def calls(tree,name):return [ast.dump(node,include_attributes=False) for node in ast.walk(tree)
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr==name]
        for name in ('make_policy','init_policy','selected_logprobs'):
            self.assertEqual(calls(old,name),calls(new,name))
        source=(LAB/'adapters/long32k_train_K6_attention_failfast_world3_5090_replay_v2.py').read_text()
        self.assertLess(source.index('dist.all_gather(reports, status)'),source.index('if decision[\'failing_ranks\']:'))


if __name__=='__main__':unittest.main()
