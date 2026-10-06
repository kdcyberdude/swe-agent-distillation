"""Real source-vs-JSON fixtures; no actual payload, resource or GPU action."""
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v3 as inherited
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v4 as parent


class CPU(inherited.CPU):
    def setUp(self):
        self.module_binding_v4=patch.object(inherited,'parent',parent);self.module_binding_v4.start()
        super().setUp()

    def tearDown(self):super().tearDown();self.module_binding_v4.stop()

    def test_real_Python_source_and_three_JSON_proofs(self):
        with tempfile.TemporaryDirectory(dir=parent.G/'tests',prefix='CURRENT_datatype_CPU_') as directory:
            root=parent.Path(directory)
            def save(name,value):
                path=root/name;path.write_text(json.dumps(value));return parent.link(path)
            plan=save('plan.json',{'frozen':'only'})
            qualified=save('qualification.json',{'actual_BASE_full144_correctness_qualified':True})
            helper=root/'helper.py';helper.write_text('# actual Python source\nx = 1\n');helper_link=parent.link(helper)
            closure=save('closure.json',{'kind':'ROOT_actual_CURRENT_baseline_before_candidate_v1','status':'pass',
                'original_worker_epoch_gone':True,'selected_GPU_apps_absent':True,'raw_gradients_rehashed':True,
                'all6_preclip':dict.fromkeys(map(str,range(6)),{}),'closure_helper':helper_link})
            manifest={'shared_backing_plan':plan,'actual_BASE_cycle_qualification':qualified,
                'original_CURRENT_baseline_closure':closure,'source_sha256':{}}
            common=SimpleNamespace(stream_runtime_gates=lambda item:None,mlp_runtime_gates=lambda item:None)
            with patch.dict(sys.modules,{'native_CURRENT_shared_MLP_stream_runtime_v1':SimpleNamespace(BASE_QUALIFICATION=qualified),
                    'BASE_shared_host_MLP_stream_cycle_common_v1':common}):
                parent.candidate_source_gate(manifest)  # Real inherited c.checked/p.sha; source must never JSON-decode.
                self.assertEqual(manifest['source_sha256'][str(helper.relative_to(parent.R))],helper_link['sha256'])
                helper.write_text('# changed Python source\nx = 2\n')
                with self.assertRaisesRegex(RuntimeError,'source SHA'):parent.candidate_source_gate(manifest)
                helper.write_text('# actual Python source\nx = 1\n')
                (root/'plan.json').write_text('this remains an actual JSON-proof input')
                manifest['shared_backing_plan']=parent.link(root/'plan.json')
                with self.assertRaises(json.JSONDecodeError):parent.candidate_source_gate(manifest)

if __name__=='__main__':unittest.main()
