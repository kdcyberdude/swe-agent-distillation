"""Installed external→internal request mapping + full terminal CPU fixtures."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from e2b_sampler_distribution_witness_v3 import bind_internal_id
import e2b_actor_density_v4 as worker


class Binding(unittest.TestCase):
    def test_actual_installed_assign_request_id_maps_then_remains_bound(self):
        from vllm.v1.engine.input_processor import InputProcessor
        from vllm.v1.engine import input_processor
        request=SimpleNamespace(request_id='cmpl-fixture-0',external_req_id=None)
        with patch.object(input_processor,'random_uuid',return_value='b8ec1dc0ffffffff'),patch.object(input_processor.envs,'VLLM_DISABLE_REQUEST_ID_RANDOMIZATION',False):
            InputProcessor.assign_request_id(request)
        self.assertEqual(request.external_req_id,'cmpl-fixture-0')
        self.assertEqual(request.request_id,'cmpl-fixture-0-b8ec1dc0')
        self.assertEqual(bind_internal_id(request.external_req_id,request.request_id,request.request_id),request.request_id)
        self.assertFalse(torch.cuda.is_initialized())
    def test_wrong_prefix_suffix_length_hex_and_rebound_reject(self):
        external='cmpl-fixture-0'
        for actual in ['cmpl-other-0-b8ec1dc0',external,external+'-b8ec1dc00',external+'-b8ec1dcZ']:
            with self.assertRaises(ValueError):bind_internal_id(external,actual)
        with self.assertRaises(ValueError):bind_internal_id(external,external+'-b8ec1dc0',external+'-11111111')
    def test_actual_external_internal_binding_survives_terminal_http_check(self):
        from test_e2b_actor_density_v2 import fixture
        body,parsed,witness,armed=fixture()
        witness['internal_engine_request_id']=witness['engine_request_id']+'-b8ec1dc0'
        for step in witness['steps']:
            step['external_engine_request_id']=witness['engine_request_id']
            step['engine_request_id']=witness['internal_engine_request_id']
        self.assertEqual(worker.terminal_witness(body,parsed,witness,armed)['generated_token_ids'],[4,5])
        witness['steps'][1]['engine_request_id']='cmpl-fixture-0-11111111'
        with self.assertRaises(ValueError):worker.terminal_witness(body,parsed,witness,armed)


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
