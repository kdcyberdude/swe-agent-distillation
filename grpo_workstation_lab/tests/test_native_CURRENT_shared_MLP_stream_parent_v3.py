"""CPU-only explicit candidate entry/runtime/source-provenance routing fixtures."""
import copy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v2 as inherited
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v3 as parent


class CPU(inherited.CPU):
    def setUp(self):
        self.module_binding=patch.object(inherited,'parent',parent); self.module_binding.start()
        super().setUp()
        self.sidecar=SimpleNamespace(source_gate=lambda manifest:{'source_sha256':{'explicit_candidate_glue_fixture':'0'*64}},
            augment_runtime_contract=lambda contract,manifest:{**copy.deepcopy(contract),
                'controlled_CURRENT_execution':{**contract.get('controlled_CURRENT_execution',{}),
                    'metadata_gate':manifest['metadata_sidecar_provenance']}})
        self.sidecar_binding=patch.dict(sys.modules,{'native_CURRENT_candidate_audit_provenance_gate_v1':self.sidecar})
        self.sidecar_binding.start()

    def tearDown(self):
        self.sidecar_binding.stop(); super().tearDown(); self.module_binding.stop()

    def test_actual_private_parent_globals_and_candidate_entry(self):
        for name in ('_v2_build','_previous_build','_outer_build','_current_build','_outer_execute',
                '_execute_v4','_released','main','_original_cpu_ready'):
            self.assertIs(getattr(parent,name).__globals__,vars(parent),name)
        self.generated_build('candidate')
        self.assertEqual(parent.LEARNER,parent.G/'adapters/native_CURRENT_shared_MLP_stream_update_v2.py')

    def test_CPU_ready_exact_metadata_gate_augmentation_only(self):
        contract={'kind':'ACTUAL_NEW_CONTRACT_fixture','COMMON_deterministic_algorithms':True,
            'controlled_CURRENT_execution':{'arm':'candidate','numeric_source':'immutable690'}}
        declaration={'kind':'CURRENT_V6_native_audit_provenance_gate_v1'}
        original=copy.deepcopy(contract)
        with patch.object(parent,'_original_cpu_ready',return_value={'runtime_contract':contract,'updates_before':4,'CUDA_initialized':False}):
            result=parent.cpu_ready({'controlled_arm':'candidate','controlled_manifest':{'metadata_sidecar_provenance':declaration}})
        self.assertEqual(result['runtime_contract']['controlled_CURRENT_execution']['metadata_gate'],declaration)
        fixed=copy.deepcopy(result['runtime_contract']); fixed['controlled_CURRENT_execution'].pop('metadata_gate')
        self.assertEqual(fixed,original); self.assertEqual(contract,original)
        self.assertFalse(result['CUDA_initialized']); self.assertEqual(result['updates_before'],4)

if __name__=='__main__': unittest.main()
