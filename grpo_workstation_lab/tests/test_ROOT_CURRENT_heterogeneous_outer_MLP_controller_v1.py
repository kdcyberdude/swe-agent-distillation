"""Held metadata and corrected argv only; no live phase, port or payload calls."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters')]
spec=importlib.util.spec_from_file_location('controller',LAB/'orchestration/run_ROOT_CURRENT_heterogeneous_outer_MLP_cycle_v1.py')
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)


def fixture():
    common=controller.common
    packet,peer,plan,readout_prep=(common.checked(ref) for ref in (controller.PACKET,controller.PEER,controller.PLAN,controller.READOUT_PREPARATION))
    prior={'path':'future-original-outer-qualifier','sha256':'a'*64}
    sequence={'path':'future-three-closed','sha256':'b'*64}
    readout={'path':'future-three-readout','sha256':'c'*64}
    clock={'path':'future-new-clock','sha256':'d'*64}
    recipe={'path':plan['recipe_materialization']['create_only_future_path'],'sha256':'e'*64}
    control={'kind':'ROOT_CURRENT_heterogeneous_outer_MLP_exact_once_controller_v1',
        'controller_source':common.link(Path(controller.__file__)),'unchanged_wait_command_source':common.link(Path(common.__file__)),
        'reused_cycle_tail_source':controller.TAIL_SOURCE,'ROOT_explicitly_selected_configuration':'heterogeneous32_8_outer_MLP_cudaMallocAsync',
        'ROOT_execution_authorized_once':True,'source_packet':controller.PACKET,'independent_review':controller.PEER,
        'corrected_argv_plan':controller.PLAN,'connections_readout_preparation':controller.READOUT_PREPARATION,
        'actual_outer_qualification':prior,'actual_connections_closed':sequence,'actual_connections_readout':readout,
        'charged_start_anchor':clock,'runtime_recipe':recipe}
    proof={'kind':'ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1','status':'pass','actual_CURRENT_P4_group5_cycle_correctness_qualified':True}
    closed={'status':'pass','lease':{'ended':True}}
    seq={'kind':'ROOT_actual_V8_connections_three_cold_controls_closed_v1','status':'pass','preceding_qualification':prior,
        'arms':[{'arm':arm,'expected_connections':count,'closed':{'path':f'future-{arm}-closed','sha256':'f'*64}}
            for arm,count in zip(('eight_before','thirtytwo','eight_after'),(8,32,8))],'complete':{'time_ns':100}}
    observed={'kind':'ROOT_V8_connections_three_controls_CPU_readout_v1','status':'pass_metadata_analysis_only',
        'inputs':{'final_sequence':sequence},'rows':[{}]*12}
    anchor={'kind':'ROOT_actual_CURRENT_heterogeneous_outer_MLP_pre_recipe_charged_clock_anchor_v1','time_ns':200,'boot_id':'fixture-boot'}
    basis=common.checked(plan['recipe_materialization']['basis']);desc=copy.deepcopy(plan['recipe_materialization']['descriptor_template'])
    desc['actual_predecessor_full_cycle']=prior
    values={str(Path('future-control').resolve()):control,prior['path']:proof,sequence['path']:seq,readout['path']:observed,clock['path']:anchor,
        recipe['path']:{**basis,'heterogeneous_execution':desc},**{f'future-{arm}-closed':closed for arm in ('eight_before','thirtytwo','eight_after')}}
    original=common.checked
    return control,values,lambda ref:values[ref['path']] if ref['path'] in values else original(ref)


class Tests(unittest.TestCase):
    def context(self,reader):
        stack=contextlib.ExitStack();stack.enter_context(patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}))
        stack.enter_context(patch.object(controller.common,'checked',side_effect=reader))
        return stack

    def test_corrected_plan_and_actual_gates_before_ports(self):
        control,values,reader=fixture()
        import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as gate
        class MetadataStat:
            st_mtime_ns=200
        with self.context(reader),patch.object(gate,'predecessor_evidence',return_value={}) as previous, \
            patch.object(controller,'current_boot_id',return_value='fixture-boot'), \
            patch.object(controller.Path,'stat',return_value=MetadataStat()), \
            patch.object(controller.Path,'exists',return_value=False), \
            patch.object(controller,'require_ports_free') as ports:
            result=controller.prepare(Path('future-control'),'0'*64)
        self.assertEqual(previous.call_count,1);ports.assert_called_once()
        self.assertEqual(result[-1][result[-1].index('--V6-review-sha')+1],
            '7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2')
        self.assertEqual(result[3]['update_natural_closure_argv'][2:4],['--execute','--artifact'])
        self.assertNotIn('torch',sys.modules)

    def test_missing_failed_previous_and_no_explicit_selection_refuse_before_ports(self):
        control,values,reader=fixture();proof=values['future-original-outer-qualifier']
        for change in ('failed','missing','selection'):
            with self.context(reader),patch.object(controller,'require_ports_free') as ports:
                if change=='failed':proof['status']='failed'
                elif change=='missing':saved=values.pop('future-original-outer-qualifier')
                else:control['ROOT_execution_authorized_once']=False
                with self.assertRaises((RuntimeError,FileNotFoundError)):
                    controller.prepare(Path('future-control'),'0'*64)
                ports.assert_not_called()
                if change=='failed':proof['status']='pass'
                elif change=='missing':values['future-original-outer-qualifier']=saved

    def test_default_no_actions_and_exact_old_tail_protocol(self):
        with patch.object(sys,'argv',['controller']),patch.object(controller.common,'command_once') as command, \
            patch.object(controller.common,'wait_natural') as wait,patch.object(controller,'require_ports_free') as ports,contextlib.redirect_stdout(io.StringIO()) as out:
            controller.main()
        self.assertEqual(json.loads(out.getvalue())['GPU_actions'],0)
        command.assert_not_called();wait.assert_not_called();ports.assert_not_called()
        tree=controller._execute
        calls=[node for node in controller.ast.walk(tree) if isinstance(node,controller.ast.Call)
            and controller.ast.unparse(node.func)=='common.command_once']
        self.assertEqual(len(calls),5)
        self.assertEqual(controller._changes,{'closures':2,'predecessor':1,'charged_end_fields':2})
        text=controller.ast.unparse(tree)
        self.assertIn("plan['original_fresh_natural_closure_argv']",text)
        self.assertNotIn('saved_eight_cycle_qualification',text)
        self.assertIn('ROOT_actual_native_CURRENT_heterogeneous_outer_MLP_cycle_qualification_v1.json',text)
        self.assertLess(text.index('closure = common.command_once'),text.index('charged_end = common.anchor()'))
        self.assertIn("'phase_end_clock_anchor': charged_end",text)


if __name__=='__main__':unittest.main()
