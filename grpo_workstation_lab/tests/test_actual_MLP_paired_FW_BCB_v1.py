"""Four bounded CPU caller/entry checks; no actual operands or CUDA execution."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import torch
from transformers import Gemma4TextConfig
import actual_MLP_paired_FW_BCB_component_v1 as c
import launch_actual_MLP_paired_FW_BCB_parent_v1 as p
from test_qat_native_marlin_paired_MLP_forward_v1 import Fixture, same_bytes
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
from qat_recomputed_mlp_policy_v1 import RecomputedMLP


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_default_dry_build_source_pins_no_live_or_payload_calls(self):
        config = p.controls.load(c.CONFIG)
        digest = c.shared.digest
        def metadata_only(path):
            self.assertNotEqual(Path(path).suffix, '.bf16')
            self.assertNotEqual(Path(path).name, 'model.safetensors')
            return digest(path)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'CPU_fixture_packet.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 4, 'CUDA_initialized': False,
                'kind': 'actual_MLP_paired_FW_BCB_v1_CPU_candidate', 'config_sha256': p.p.sha(c.CONFIG),
                'execution_source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(p.build.__globals__, PACKET=packet), \
                    patch.dict(p.main.__globals__, live_preflight=lambda _: self.fail('Dry entry queried resources')), \
                    patch.object(c.shared, 'digest', side_effect=metadata_only), \
                    patch.object(sys, 'argv', ['CPU_default_dry']), contextlib.redirect_stdout(output):
                p.main()
            row = json.loads(output.getvalue())
            self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['id'], c.IDENT)
            self.assertEqual(row['resource_request']['ports'], [29819])
            self.assertEqual(row['resource_request']['physical_gpu_indices'], [5])
            self.assertEqual(row['optimizer_steps'], 0)
        self.assertIs(p.main.__globals__['build'], p.build)
        self.assertIs(p.build.__globals__['probe'], c)
        self.assertIs(c.mapped_dense, c._mlp_v2_source.mapped_dense)
        self.assertIs(c.measured_phase.__globals__['measured'], c.measured)

    def test_actual_build_callback_original_checkpoint_and_tiny_raw_parity(self):
        f = Fixture()
        config = Gemma4TextConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=60,
            num_kv_shared_layers=0, use_double_wide_mlp=False, hidden_activation='gelu_pytorch_tanh')
        dense = {name + '_proj': value for name, value in f.weights.items()}
        specs = {name + '_proj': value for name, value in f.specs.items()}
        gen = torch.Generator(device='cpu').manual_seed(13)
        inputs = (torch.randn((1, 1025, 8), generator=gen) / 8).to(torch.bfloat16)
        dy = (torch.randn(inputs.shape, generator=gen) / 16).to(torch.bfloat16)
        saved, calls = [], []
        with patch.object(c.paired_fw, '_FULL_NATIVE_FORWARD', f.fake_native), \
                patch.dict(c.paired_fw.shared._scope, shared_native_forward=f.fake_native), full_precision_bf16_reduction():
            for paired in (False, True):
                cache = f.cache(); vjp = c.paired_fw.original.make_mlp_cached_native_vjp(cache)
                module = c.build_mlp(config, dense, specs, vjp, lambda _: None, cache=cache, paired=paired)
                self.assertIs(module.forward.__func__, RecomputedMLP.forward)
                if not paired: self.assertIs(module._original_forward, actor_aligned_gelu_forward)
                f.calls.clear()
                x = inputs.clone().requires_grad_()
                try:
                    with torch.autograd.graph.save_on_cpu(pin_memory=False): output = module(x)
                    output.backward(dy)
                    self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
                    saved.append((output.detach().clone(), x.grad.clone(), cache.readout()))
                    calls.append(sum(row['group_shape'] == (32, 8) for row in f.calls))
                finally:
                    cache.clear(); self.assertTrue(cache.empty()); del module
        self.assertTrue(same_bytes(saved[0][0], saved[1][0])); self.assertTrue(same_bytes(saved[0][1], saved[1][1]))
        self.assertEqual(calls[0], 2 * calls[1]); self.assertGreater(calls[1], 2)
        self.assertEqual(saved[0][2]['copy_calls'], saved[1][2]['copy_calls'])
        self.assertEqual(saved[0][2]['hits'], saved[1][2]['hits'])

    def test_effective_all_arm_fresh_cache_guards_and_native_counter_readout(self):
        loop = next(node for node in ast.walk(c._run_tree) if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name) and node.target.id == 'name'
            and isinstance(node.iter, ast.Name) and node.iter.id == 'ORDER')
        prefix = ast.Module(body=copy.deepcopy(loop.body[:2]), type_ignores=[])
        code = compile(ast.fix_missing_locations(prefix), '<ACTUAL_LOOP_CACHE_PREFIX_ONLY>', 'exec')
        caches = []
        for name in c.ORDER:
            namespace = {'candidate': c.paired_fw.original, 'INPUTS_SHA': c.INPUTS_SHA}
            exec(code, namespace); caches.append(namespace['cache'])
        self.assertEqual(len({id(cache) for cache in caches}), 3)
        self.assertTrue(all(cache.empty() and cache.copy_calls == cache.hits == 0 for cache in caches))
        guard = next(node for node in loop.body if isinstance(node, ast.If) and isinstance(node.test, ast.Constant)
            and node.test.value is True)
        condition = guard.body[0].value.args[0]
        check = compile(ast.Expression(condition), '<ACTUAL_ALL_ARM_CACHE_COUNT_PREDICATE>', 'eval')
        good = {'copy_calls':3,'hits':24,'copied_operand_bytes':693633024,'peak_retained_bytes':693633024}
        self.assertTrue(eval(check, {}, {'readout':good}))
        for change in ({'copy_calls':6}, {'hits':48}, {'peak_retained_bytes':1}):
            self.assertFalse(eval(check, {}, {'readout':{**good,**change}}))
        native = c.paired_fw.shared.native
        with patch.object(c._mlp_v2_source, 'measured', return_value=({'fixture':'CPU'}, {'total_seconds':1.})), \
                patch.object(native, 'cache_readout', side_effect=[{'native_forward_calls':2},{'native_forward_calls':5}]):
            _, timing = c.measured(None, None, None, None)
        self.assertEqual(timing['actual_native_FW_calls'], 3)
        self.assertTrue(c.CONTRACT['all_three_arms_original_cached_dense_VJP'])
        self.assertTrue(c.CONTRACT['fresh_dense_cache_per_phase'])
        self.assertFalse(c.CONTRACT['actual_M1_layout_check_included'])

    def test_changed_geometry_port_child_argv_and_cached_arm_contract_refused(self):
        good = c.shared.read_json(c.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            path = Path(directory) / 'CPU_wrong_boundary.json'
            for section, key, value in (('resource_request','ports',[29810]),
                    ('component_contract','length',1024),
                    ('component_contract','all_three_arms_original_cached_dense_VJP',False)):
                bad = copy.deepcopy(good); bad[section][key] = value; path.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError): c.preflight(path)
            bad = copy.deepcopy(good); bad['command'][-3] = str(LAB / 'adapters/actual_MLP_dense_cache_BCB_component_v2.py')
            path.write_text(json.dumps(bad))
            with self.assertRaises(RuntimeError): c.preflight(path)


if __name__ == '__main__': unittest.main()
