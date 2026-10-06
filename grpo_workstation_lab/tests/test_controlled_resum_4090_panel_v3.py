"""Focused final ordering, prior-panel denominator and unchanged admission checks."""
import copy
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1];sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters')]
import launch_controlled_resum_4090_panel_parent_v3 as root

class Panel(unittest.TestCase):
    def test_final_six_and_unchanged_execution(self):
        manifest=root.build();cells=manifest['initial_cells']
        original=root.c.previous.sources()[0]['episode_execution']['worker_queue'][12:18]
        self.assertEqual([(x['order'],x['canonical_task_number'],x['arm']) for x in cells],[
            (12,30,'recent32k'),(13,30,'summary32k'),(14,30,'append262k'),
            (15,2,'summary32k'),(16,2,'append262k'),(17,2,'recent32k')])
        for a,b in zip(original,cells):
            expected=list(a['argv']);expected[1]=str(Path(root.runner.__file__))
            expected[expected.index('--output-dir')+1]=b['output_directory']
            expected[expected.index('--server-config')+1]=str(root.c.ACTOR/'server_config.json')
            self.assertEqual(expected,b['argv']);self.assertIn(root.c.PANEL,Path(b['output_directory']).parents)
        self.assertEqual(manifest['id'],'CONTROLLEDRESUM4090PANEL3')
        self.assertEqual(manifest['fixed_original_worker_queue_slice'],[12,18])
        self.assertEqual(manifest['resource_request']['timeout_seconds'],11400)
        self.assertFalse(manifest['automatic_full_panel_expansion']);self.assertFalse(manifest['optimizer_admission'])
        self.assertIs(root.runner.request_controls,root.runner.previous.request_controls)
        self.assertIs(root.entry.validate_episode,root.entry.previous.validate_episode)
        for new,old in [(root.runner.main,root.runner.previous.main),(root.entry.main,root.entry.previous.main),
            (root.admission,root.previous.admission),(root.runtime_guard,root.previous.runtime_guard),
            (root._main,root.previous.main)]:self.assertEqual(new.__code__.co_code,old.__code__.co_code)
        self.assertEqual(root.admission.__globals__['pilot'].PANEL,root.prior_common.PANEL)
        self.assertEqual(root.admission.__globals__['previous'].c.PANEL_UNIT,root.prior_common.PANEL_UNIT)

    def test_prior_six_cost_and_failure_ledger(self):
        records=[{'order':i,'original_plan_order':i+6,'task_number':n,'arm':a,'status':'complete',
            'qualified_resolved':i%2==0,'actual_HTTP_cost':{'cost_observation_complete':True}}
            for i,(n,a) in enumerate(root.ORDER)]
        report={'kind':'controlled_resum_4090_panel_CPU_readout_v2','panel_number':2,
            'status':'final_six_cell_readout','planned_cells':6,'terminal_cells':6,'pending_cells':0,
            'cost_denominator_is_all_six_planned_cells_when_terminal':True,'records':records,
            'failure_cells_including_unresolved_complete':3}
        self.assertEqual(root.check_pilot(report),3)
        for key,value in [('panel_number',1),('terminal_cells',5),('pending_cells',1),
            ('failure_cells_including_unresolved_complete',0)]:
            with self.assertRaises(RuntimeError):root.check_pilot({**report,key:value})
        for field,value in [('original_plan_order',0),('status','timeout')]:
            bad=copy.deepcopy(report);bad['records'][0][field]=value
            if field=='status':bad['failure_cells_including_unresolved_complete']=4
            with self.assertRaises(RuntimeError):root.check_pilot(bad)

    def test_runtime_guard_preserved_and_no_default_actions(self):
        owner={'main_pid':492236}
        self.assertEqual(root.runtime_guard(14400*1000000,1000000,1000000,14400,None,owner),14400)
        with self.assertRaises(RuntimeError):root.runtime_guard(14400*1000000,1000000,3001*1000000,14400,None,owner)
        self.assertEqual(root._main.__globals__['PACKET'],root.PACKET)
        self.assertEqual(root._main.__globals__['build'],root.build)

if __name__=='__main__':unittest.main()
