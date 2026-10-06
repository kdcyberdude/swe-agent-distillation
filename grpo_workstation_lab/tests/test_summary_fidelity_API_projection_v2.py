"""Actual envelope regressions; projection math and raw messages stay unchanged."""
import copy
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import summary_fidelity_API_projection_v2 as helper

class Envelope(unittest.TestCase):
    def test_actual_nested_and_direct_envelopes(self):
        config={'model':{'set_cache_control':None}}
        for raw,location in [({'info':{'config':config},'messages':[{'role':'system','content':'s'}]},'info.config'),
            ({'config':config,'messages':[]},'config')]:
            before=copy.deepcopy(raw)
            self.assertEqual(helper.trajectory_config(raw),(config,location));self.assertEqual(raw,before)
        self.assertIs(helper.projected_incremental,helper.previous.projected_incremental)

    def test_ambiguous_missing_or_changed_configuration_rejected(self):
        for raw in ({'messages':[]},{'info':{'config':{'model':{}}}},
            {'info':{'config':{'model':{'set_cache_control':'ephemeral'}}}},
            {'config':{'model':{'set_cache_control':None}},'info':{'config':{'model':{'set_cache_control':False}}}}):
            with self.assertRaises(ValueError):helper.trajectory_config(raw)

if __name__=='__main__':unittest.main()
