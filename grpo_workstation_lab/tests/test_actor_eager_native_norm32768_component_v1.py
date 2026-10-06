from pathlib import Path
import json
import sys
import tempfile
import unittest

import torch

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'))
import actor_eager_native_norm32768_component_v1 as component


class NativeNormComponentCPUChecks(unittest.TestCase):
    def test_actual_saved_rows_have_exact_three_weight_and_head_shapes(self):
        path=LAB/'experiments/ACTOR93ACTUALNORMTWOCASEWORLD34090V1/rank_0_actual_norm_input_output_rows.pt'
        rows=component.selected_rows(path)
        self.assertEqual([tuple(row['input'].shape) for row in rows],[(5376,),(512,),(512,)])
        self.assertEqual([case['heads'] for case in component.CASES],[1,32,4])
        self.assertTrue(all(not row['input'].requires_grad for row in rows))
        self.assertTrue(all(torch.isfinite(row['input']).all() for row in rows))
        self.assertNotIn('weight',rows[-1]);self.assertFalse(torch.cuda.is_initialized())

    def test_preflight_rejects_wrong_resources_and_optimizer_scope_before_CUDA(self):
        manifest={'id':component.IDENT,'unit':component.UNIT,'component_contract':component.CONTRACT,
            'resource_request':{'physical_gpu_indices':[0,1,5],'ports':[29765],'docker_slots':0,'cpu_threads':12,
                'host_ram_peak_gib_estimate':24,'host_ram_reserve_gib':8,'per_gpu_peak_vram_gib_estimate':8},
            'optimizer_steps':0,'full_model_loaded':False,'qualified_for_optimizer':False,'source_sha256':{},
            'row_receipt':'grpo_workstation_lab/experiments/ACTOR93ACTUALNORMTWOCASEWORLD34090V1/rank_0_actual_norm_capture_receipt.json',
            'row_artifact':'grpo_workstation_lab/experiments/ACTOR93ACTUALNORMTWOCASEWORLD34090V1/rank_0_actual_norm_input_output_rows.pt'}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'manifest.json';path.write_text(json.dumps(manifest));component.preflight(path)
            for field,bad in (('optimizer_steps',1),('full_model_loaded',True),('qualified_for_optimizer',True)):
                altered={**manifest,field:bad};path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(RuntimeError,'No policy/update'):component.preflight(path)
            altered={**manifest,'resource_request':{**manifest['resource_request'],'physical_gpu_indices':[2,3,4]}}
            path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(RuntimeError,'three5090'):component.preflight(path)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
