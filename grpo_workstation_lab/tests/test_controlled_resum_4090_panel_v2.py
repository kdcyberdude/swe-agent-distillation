"""Focused second-six ordering/failure accounting/runtime guards; no live actions."""
import copy
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1];sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'adapters')]
import launch_controlled_resum_4090_panel_parent_v2 as root

class Panel(unittest.TestCase):
    def test_fixed_next_six_and_unchanged_execution(self):
        manifest=root.build();cells=manifest['initial_cells'];original=root.c.previous.sources()[0]['episode_execution']['worker_queue'][6:12]
        self.assertEqual([(x['order'],x['canonical_task_number'],x['arm']) for x in cells],
            [(6,8,'summary32k'),(7,8,'append262k'),(8,8,'recent32k'),(9,19,'append262k'),(10,19,'recent32k'),(11,19,'summary32k')])
        for a,b in zip(original,cells):
            expected=list(a['argv']);expected[1]=str(Path(root.runner.__file__))
            expected[expected.index('--output-dir')+1]=b['output_directory']
            expected[expected.index('--server-config')+1]=str(root.c.ACTOR/'server_config.json')
            self.assertEqual(expected,b['argv']);self.assertIn(root.c.PANEL,Path(b['output_directory']).parents)
        self.assertEqual(manifest['id'],'CONTROLLEDRESUM4090PANEL2');self.assertEqual(manifest['fixed_original_worker_queue_slice'],[6,12])
        self.assertEqual(manifest['episode_timeout_seconds'],1800);self.assertEqual(manifest['resource_request']['timeout_seconds'],11400)
        self.assertEqual((manifest['resource_request']['host_ram_peak_gib_estimate'],manifest['resource_request']['cpu_threads']),(12,4))
        self.assertFalse(manifest['automatic_full_panel_expansion']);self.assertFalse(manifest['optimizer_admission'])
        self.assertIs(root.runner.request_controls,root.runner.previous.request_controls)
        self.assertEqual(root.runner.main.__code__.co_code,root.runner.previous.main.__code__.co_code)
        self.assertEqual(root.entry.main.__code__.co_code,root.entry.previous.main.__code__.co_code)
        self.assertIs(root.entry.validate_episode,root.entry.previous.validate_episode)
    def test_bounded_remaining_runtime_and_actual_amendment(self):
        owner={'main_pid':492236};amendment={'kind':'owned_warm_actor_runtime_only_amendment_v1',
            'original_owner':owner,'same_actual_owner_verified':True,'unchanged_GPU_model_math_and_sampling':True,
            'unchanged_memory_limits':True,'original_user_deadline_changed':False,
            'original_manifest_timeout_seconds':14400,'effective_actual_runtime_max_seconds':18000}
        self.assertEqual(root.runtime_guard(14400*1000000,1000000,1000000,14400,None,owner),14400)
        self.assertEqual(root.runtime_guard(18000*1000000,1000000,1000000,14400,amendment,owner),18000)
        for runtime,now,receipt in [(14400*1000000,3001*1000000,None),(18000*1000000,1000000,None),
            (2**64-1,1000000,amendment),(18000*1000000,1000000,{**amendment,'original_owner':{'main_pid':0}})]:
            with self.assertRaises(RuntimeError):root.runtime_guard(runtime,1000000,now,14400,receipt,owner)
    def test_unresolved_cells_counted_not_used_for_selection(self):
        records=[{'order':order,'task_number':number,'arm':arm,'status':'complete',
            'qualified_resolved':order%2==0,'actual_HTTP_cost':{'cost_observation_complete':True}}
            for order,(number,arm) in enumerate(root.pilot.ORDER)]
        report={'kind':'controlled_resum_4090_panel_CPU_readout_v1','status':'final_six_cell_readout',
            'planned_cells':6,'terminal_cells':6,'pending_cells':0,'cost_denominator_is_all_six_planned_cells_when_terminal':True,
            'records':records,'failure_cells_including_unresolved_complete':3}
        self.assertEqual(root.check_pilot(report),3)
        for key,value in [('terminal_cells',5),('pending_cells',1),('failure_cells_including_unresolved_complete',0)]:
            with self.assertRaises(RuntimeError):root.check_pilot({**report,key:value})
        bad=copy.deepcopy(report);bad['records'][0]['status']='timeout';bad['failure_cells_including_unresolved_complete']=4
        with self.assertRaises(RuntimeError):root.check_pilot(bad)

if __name__=='__main__':unittest.main()
