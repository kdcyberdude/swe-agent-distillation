"""Balanced capacity provenance and unchanged numeric/owner gate checks."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import single5090_capacity32k_parent_v3 as parent
import torch


class BalancedCapacity(unittest.TestCase):
    def setUp(self):
        self.model = {'path': str(parent.CURRENT_MODEL_RECEIPT), 'sha256': parent.sha(parent.CURRENT_MODEL_RECEIPT)}
        parent.configure_namespace('SINGLE5090CAPACITYBALANCEDCPU1', 8077, 1, self.model)

    def tearDown(self):
        self.assertFalse(parent.OUT.exists()); self.assertFalse(parent.TMP.exists())
        self.assertFalse(torch.cuda.is_initialized())

    def response(self):
        body = parent.numeric.request_body()
        return {'model':body['model'], 'usage':{'prompt_tokens':16384,'completion_tokens':16384,'total_tokens':32768},
            'choices':[{'index':0,'prompt_token_ids':body['prompt'], 'token_ids':[235]*16384,
                'logprobs':{'token_logprobs':[-1.25]*16384},'finish_reason':'length'}]}

    def test_exact_balanced_prompt_generated_ID_and_finite_raw_score_provenance(self):
        body = parent.numeric.request_body()
        self.assertEqual(body['prompt'], [2]+[235]*16383)
        self.assertEqual(body['max_tokens'],16384); self.assertTrue(body['ignore_eos'])
        self.assertTrue(body['return_token_ids']); self.assertEqual(body['logprobs'],0)
        result=parent.numeric.verify_response(self.response(),body)
        self.assertEqual((result['input_tokens'],result['output_tokens'],result['combined_tokens']),(16384,16384,32768))
        self.assertTrue(result['finite_HTTP_logprobs'])
        old=parent.numeric._prior.request_body()
        self.assertEqual({key:value for key,value in body.items() if key not in ('prompt','max_tokens')},
                         {key:value for key,value in old.items() if key not in ('prompt','max_tokens')})

    def test_short_wrong_total_wrong_ID_prompt_EOS_and_nonfinite_response_are_refused(self):
        body=parent.numeric.request_body()
        changes=[lambda r:r['usage'].update(prompt_tokens=32760), lambda r:r['usage'].update(total_tokens=32769),
            lambda r:r['choices'][0].update(token_ids=[235]*8), lambda r:r['choices'][0].update(finish_reason='stop'),
            lambda r:r['choices'][0].update(prompt_token_ids=[2]+[236]*16383),
            lambda r:r['choices'][0]['token_ids'].__setitem__(2,True),
            lambda r:r['choices'][0]['token_ids'].__setitem__(2,262144),
            lambda r:r['choices'][0]['logprobs']['token_logprobs'].__setitem__(2,float('nan')),
            lambda r:r['choices'][0]['logprobs']['token_logprobs'].__setitem__(2,float('inf')),
            lambda r:r.update(model='other')]
        for change in changes:
            response=self.response(); change(response)
            with self.assertRaises(ValueError):parent.numeric.verify_response(response,body)

    def test_only_expected_numeric_AST_deltas_preserve_all_memory_and_full60_checks(self):
        expected=copy.deepcopy(parent.numeric._prior._tree)
        actual=copy.deepcopy(parent.numeric._tree)
        for tree in (expected,actual):
            for function in tree.body:
                if not isinstance(function,ast.FunctionDef):continue
                if function.name in ('request_body','verify_response'):
                    for node in ast.walk(function):
                        if isinstance(node,ast.Constant) and type(node.value) is int and node.value in (8,16383,16384,32759,32760):node.value='CAPACITY_LENGTH'
                        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value.startswith('Actual exact'):node.value='CAPACITY_ERROR'
                elif function.name=='record':
                    for node in ast.walk(function):
                        if isinstance(node,ast.Constant) and type(node.value) is int and node.value in (256,16640):node.value='RECORD_BOUND'
        self.assertEqual(ast.dump(actual),ast.dump(expected))
        for name in ('peak_free_bound','patch_runner','install'):
            old,now=getattr(parent.numeric._prior,name).__code__,getattr(parent.numeric,name).__code__
            self.assertEqual(old.co_code,now.co_code);self.assertEqual(old.co_consts,now.co_consts)
        self.assertEqual(parent._http_timeout_edits,1)
        self.assertEqual(parent.numeric.peak_free_bound(5*2**30,20*2**30,24*2**30),2**30)

    def test_three_current_boot_UUID_namespaces_keep_KV_compiled_native_and_owner_bounds(self):
        private=set()
        for gpu in (0,1,5):
            identity='SINGLE5090CAPACITYBALANCEDCPU'+str(gpu)
            parent.configure_namespace(identity,8077+gpu,gpu,self.model)
            manifest=parent.build(); request=manifest['resource_request']
            parent._prior.configure_namespace('SINGLE5090CAPACITYCPUBASE'+str(gpu),8077+gpu,gpu,self.model)
            original=parent._prior.build()
            self.assertEqual(manifest['actor_argv'],original['actor_argv'])
            self.assertEqual(request['gpu_uuids'],original['resource_request']['gpu_uuids'])
            for key in ('host_ram_peak_gib_estimate','host_ram_reserve_gib','cpu_threads','per_gpu_peak_vram_gib_estimate','per_gpu_reserve_gib','docker_slots','timeout_stop_seconds'):
                self.assertEqual(request[key],original['resource_request'][key])
            self.assertEqual(request['timeout_seconds'],3600)
            self.assertEqual(manifest['capacity_lengths'],{'prompt':16384,'completion':16384,'combined':32768})
            self.assertEqual(manifest['kernel_boot_id'],Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            self.assertTrue(all(parent.sha(parent.ROOT/path)==digest for path,digest in manifest['source_sha256'].items()))
            self.assertFalse(manifest['policy_density_qualified']);self.assertFalse(manifest['optimizer_admission'])
            private.add(parent.TMP)
        self.assertEqual(len(private),3)

    def test_wrong_receipt_old_namespace_GPU6_and_missing_execution_proof_cannot_launch(self):
        for identity,port,gpu in (('SINGLE5090CAPACITYCPUOLD',8077,1),('SINGLE5090CAPACITYBALANCED../x',8077,1),
                                 ('SINGLE5090CAPACITYBALANCEDCPU1',80,1),('SINGLE5090CAPACITYBALANCEDCPU1',8077,6)):
            with self.assertRaises(AssertionError):parent.configure_namespace(identity,port,gpu,self.model)
        parent.configure_namespace('SINGLE5090CAPACITYBALANCEDCPU1',8077,1,{**self.model,'sha256':'0'*64})
        with self.assertRaisesRegex(ValueError,'Pinned input changed'):parent.build()
        with patch.object(parent.parent,'launch') as launch,patch.object(sys,'argv',['parent','--id','SINGLE5090CAPACITYBALANCEDCPU1','--port','8077','--gpu','1','--execute']):
            with self.assertRaises(AssertionError):parent.main()
            launch.assert_not_called()

    def test_environment_default_CLI_and_opt_out_site_do_no_runtime_actions(self):
        parent.configure_namespace('SINGLE5090CAPACITYBALANCEDCPU5',8082,5,self.model)
        with patch.dict(os.environ,{'VLLM_PP_LAYER_PARTITION':'20,20,20','GRPO_LAB_CAPTURE_DIR':'wrong','OPENAI_API_KEY':'fixture'}):env=parent.environment(parent.OUT/'cache')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'5');self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'],'1')
        self.assertEqual(env['PYTHONPATH'],str(parent.SITE)+':'+str(LAB/'adapters'))
        for key in ('VLLM_PP_LAYER_PARTITION','GRPO_LAB_CAPTURE_DIR','OPENAI_API_KEY'):self.assertNotIn(key,env)
        with patch.object(parent.parent,'launch') as launch,patch.object(sys,'argv',['parent']),contextlib.redirect_stdout(io.StringIO()) as output:
            parent.main()
        self.assertEqual(json.loads(output.getvalue())['GPU_actions'],0);launch.assert_not_called()
        with patch.dict(os.environ,{},clear=True),patch.object(parent.numeric,'install') as install:
            runpy.run_path(str(parent.SITE/'sitecustomize.py'));install.assert_not_called()


if __name__=='__main__':unittest.main()
