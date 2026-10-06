"""Per-phase source reviews must gate scheduling before any service action."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'orchestration'))
import run_ROOT_CURRENT_update_fresh_controlled_arm_v2 as controller

class CPU(unittest.TestCase):
    def request(self,path):
        manifest={'id':'RESUMNATIVEK6UPDATECURRENTBASE1','controlled_arm':'baseline','production_admission':False,
            'new_rollouts':0,'campaign_counter_mutations':0,'unit':'fixture.service'}
        values={'update_manifest':manifest,'update_owner':{'unit':'fixture.service'},
            'update_closure_CPU_peer':{'status':'pass_CPU_source_scope_only','independent_review':True},
            'fresh_source_CPU_peer':{'status':'pass','independent_review':True},
            'fresh_closure_CPU_peer':{'status':'pass_CPU_source_scope_only','independent_review':True}}
        code=controller.link(Path(controller.__file__))
        control={'kind':'ROOT_CURRENT_update_fresh_controller_v1','arm':'baseline','controller_source':code}
        control.update({key:{'fixture':key} for key in values})
        control.update({key:code for key in ('update_closure_helper','fresh_parent','fresh_CPU_packet','fresh_closure_helper')})
        path.write_text(json.dumps(control));return values
    def test_truthful_source_statuses_reach_original_owned_wait(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'control.json';values=self.request(path)
            with patch.object(controller,'checked',side_effect=lambda ref:values[ref['fixture']]),\
                patch.object(controller,'wait_natural',side_effect=RuntimeError('ORIGINAL_OWNER_WAIT')) as wait:
                with self.assertRaisesRegex(RuntimeError,'ORIGINAL_OWNER_WAIT'):controller.execute(path)
                wait.assert_called_once()
    def test_wrong_closure_status_refused_before_owned_wait(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'control.json';values=self.request(path);values['update_closure_CPU_peer']['status']='pass'
            with patch.object(controller,'checked',side_effect=lambda ref:values[ref['fixture']]),patch.object(controller,'wait_natural') as wait:
                with self.assertRaisesRegex(RuntimeError,'peer check'):controller.execute(path)
                wait.assert_not_called()

if __name__=='__main__':unittest.main()
