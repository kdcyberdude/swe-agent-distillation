"""Only original scheduler/report AST runs on tiny CPU metadata fixtures."""
import ast
import copy
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from collections import namedtuple
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration')]
import root_original_UPDATE5_P5_closure_templates_v1 as c


def function_from_source(path, name, namespace):
    node = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom('__future__', [ast.alias('annotations')], 0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<ORIGINAL_CPU_METADATA_FUNCTION_ONLY>', 'exec'), namespace)
    return namespace[name]


def report_guard():
    tree = c.update5_tree()
    condition = next(node.test.operand for node in ast.walk(tree) if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp) and any(isinstance(child, ast.Constant)
        and child.value == 'Exact actual all6 complete update/coverage identity differs' for child in ast.walk(node)))
    function = ast.FunctionDef(name='check', args=ast.arguments(posonlyargs=[], args=[ast.arg('row'), ast.arg('rank'), ast.arg('owner')],
        vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]), body=[ast.Return(condition)], decorator_list=[])
    namespace = {'math': math}
    exec(compile(ast.fix_missing_locations(ast.Module([function], [])), '<ACTUAL_SOURCE_REPORT_PREDICATE_ONLY>', 'exec'), namespace)
    return namespace['check']


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def schedules(self):
        Segment = namedtuple('Segment', 'input_ids action_mask old_logprobs resum_segment_index')
        source = function_from_source(LAB.parent / 'benchmarks/resum_training.py', 'segment_schedule', {'math': math})
        parallel = function_from_source(LAB / 'adapters/qat_recomputed_serial_update_v11.py', 'parallel_segment_schedule',
            {'old': SimpleNamespace(resum=SimpleNamespace(segment_schedule=source, Segment=Segment))})
        counts = [24,24,24,24,20,24]
        rollouts = [SimpleNamespace(task_id='CPU_ONLY',rollout_id=str(index),segments=[
            Segment((index,index*24+call,7), (False,True,True), (None,0.,0.), 0) for call in range(count)])
            for index,count in enumerate(counts)]
        advantages = {('CPU_ONLY',str(index)): .5 for index in range(6)}
        return [parallel(rollouts,advantages,rank=rank,world_size=6) for rank in range(6)]

    def test_original_flat_schedule_real_only_report_and_four_zero_credit_pads(self):
        schedules = self.schedules(); real_counts=[]; keys=[]
        original = ast.parse((LAB / 'adapters/qat_recomputed_serial_update_v1.py').read_text())
        update = next(node for node in original.body if isinstance(node,ast.FunctionDef) and node.name=='update')
        loop = next(node for node in ast.walk(update) if isinstance(node,ast.For)
            and ast.unparse(node.target)=='(rollout, segment, advantage, real)')
        for rank,schedule in enumerate(schedules):
            self.assertEqual(len(schedule),24)
            namespace={'schedule':schedule,'losses':[],'policy':None,'device':None,
                'backward_segment':lambda policy,rollout,segment,advantage,device:0. if advantage==0 else 1.}
            exec(compile(ast.fix_missing_locations(ast.Module([copy.deepcopy(loop)],[])), '<ORIGINAL_REAL_ONLY_LOSS_APPEND>', 'exec'),namespace)
            real_counts.append(len(namespace['losses']))
            for rollout,segment,advantage,real in schedule:
                if real: keys.append((rollout.rollout_id,segment.input_ids))
                else:
                    self.assertEqual(advantage,0.);self.assertEqual(len(segment.input_ids),2)
                    self.assertEqual(segment.action_mask,(False,True))
        self.assertEqual(real_counts,list(c.REAL_COUNTS));self.assertEqual(len(keys),len(set(keys)));self.assertEqual(len(keys),140)
        self.assertEqual([sum(not row[3] for row in schedule) for schedule in schedules],[0,0,1,1,1,1])
        output=next(node for node in ast.walk(update) if isinstance(node,ast.Dict) and any(isinstance(key,ast.Constant) and key.value=='real_segments' for key in node.keys))
        fields={key.value:ast.unparse(value) for key,value in zip(output.keys,output.values) if isinstance(key,ast.Constant)}
        self.assertEqual(fields['rounds'],'len(schedule)');self.assertEqual(fields['real_segments'],'len(losses)')

    def test_effective_guard_accepts_true_counts_rejects_swap_pad_and_missing_action(self):
        check=report_guard();owner={'invocation_id':'CPU_fixture','control_group':'/CPU_fixture'}
        for rank,real in enumerate(c.REAL_COUNTS):
            row={'rank':rank,'optimizer_steps':1,'rounds':24,'real_segments':real,'losses':[.1]*real,
                'invocation_id':owner['invocation_id'],'worker_cgroup':'0::'+owner['control_group'],
                'maximum_real_segment_tokens':8534,'grad_norm':1.,'parity':{'calls':140,'actions':48238,'nonempty_compaction_intervals':12}}
            self.assertTrue(check(row,str(rank),owner))
            for changed in ({'rounds':23},{'real_segments':real-1},{'losses':row['losses'][:-1]},
                    {'parity':{**row['parity'],'actions':48237}},{'parity':{**row['parity'],'calls':139}},
                    {'parity':{**row['parity'],'nonempty_compaction_intervals':11}},{'rank':(rank+1)%6}):
                self.assertFalse(check({**row,**changed},str(rank),owner))
            if rank>=2:
                self.assertFalse(check({**row,'real_segments':24,'losses':[.1]*24},str(rank),owner))
        wrong_per_rollout=[24,24,24,24,20,24]
        self.assertFalse(check({**row,'rank':4,'real_segments':wrong_per_rollout[4],'losses':[.1]*20},'4',owner))

    def test_only_count_guard_changes_noncounter_logic_and_fresh_default_is_safe(self):
        for build,name in ((c.update5_tree,'root_close_actual_native_update2_v1.py'),(c.P5_restore_tree,'root_close_actual_P2_fresh_restore_v1.py')):
            original=c.source(name);changed=build();compile(changed,'<SOURCE_ONLY>','exec')
            original_constants={(node.lineno,node.col_offset):node for node in ast.walk(original) if isinstance(node,ast.Constant)}
            if build is c.update5_tree:
                condition=next(node for node in ast.walk(original) if isinstance(node,ast.Compare)
                    and ast.unparse(node)=="row['rounds'] == row['real_segments'] == len(row['losses']) == 24")
                class UndoGuard(ast.NodeTransformer):
                    def visit_BoolOp(self,node):
                        if ast.unparse(node)=="row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24, 24, 23, 23, 23, 23)[int(rank)]":return copy.deepcopy(condition)
                        return self.generic_visit(node)
                changed=UndoGuard().visit(changed)
                history=next(node for node in ast.walk(changed) if isinstance(node,ast.List) and len(node.elts)==5
                    and all(isinstance(value,ast.Constant) for value in node.elts) and tuple(value.value for value in node.elts)==c.HISTORY)
                history.elts=history.elts[:2]
            else:
                entry=changed.body.pop();self.assertIn("add_argument('--execute'",ast.unparse(entry));changed.body.append(copy.deepcopy(original.body[-1]))
            class UndoConstants(ast.NodeTransformer):
                def visit_Constant(self,node):return copy.deepcopy(original_constants.get((node.lineno,node.col_offset),node))
                def visit_Name(self,node):
                    if node.id.startswith('PENDING_ACTUAL_'):return copy.deepcopy(original_constants[(node.lineno,node.col_offset)])
                    return node
            changed=UndoConstants().visit(changed)
            self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(original,include_attributes=False))
        update_names={node.id for node in ast.walk(c.update5_tree()) if isinstance(node,ast.Name) and node.id.startswith('PENDING_ACTUAL_')}
        restore_names={node.id for node in ast.walk(c.P5_restore_tree()) if isinstance(node,ast.Name) and node.id.startswith('PENDING_ACTUAL_')}
        self.assertEqual(len(update_names),3);self.assertEqual(len(restore_names),4)


if __name__=='__main__':unittest.main()
