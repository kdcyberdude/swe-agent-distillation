"""Four bounded CPU integration/owner-proof checks; synthetic tensors only."""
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
import actual_MLP_megakernel_pair_BCB_component_v1 as c
import launch_actual_MLP_megakernel_pair_BCB_parent_v1 as p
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

    def test_real_default_dry_fresh_entry_and_source_pins(self):
        config = p.controls.load(c.CONFIG)
        digest = c.shared.digest
        def metadata_only(path):
            self.assertNotEqual(Path(path).suffix, '.bf16')
            self.assertNotEqual(Path(path).name, 'model.safetensors')
            return digest(path)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            packet = Path(directory) / 'CPU_fixture_packet.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 4, 'CUDA_initialized': False,
                'kind': 'actual_MLP_megakernel_pair_BCB_v1_CPU_candidate', 'config_sha256': p.p.sha(c.CONFIG),
                'execution_source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(p.build.__globals__, PACKET=packet), \
                    patch.dict(p.main.__globals__, live_preflight=lambda _: self.fail('Dry entry queried resources')), \
                    patch.object(c.shared, 'digest', side_effect=metadata_only), \
                    patch.object(sys, 'argv', ['CPU_default_dry']), contextlib.redirect_stdout(output):
                p.main()
            row = json.loads(output.getvalue())
            self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['id'], c.IDENT)
            self.assertEqual(row['resource_request']['ports'], [29820])
            self.assertEqual(row['resource_request']['physical_gpu_indices'], [5])
            self.assertEqual(row['optimizer_steps'], 0)
        self.assertIs(p.main.__globals__['build'], p.build)
        self.assertIs(p.build.__globals__['probe'], c)
        self.assertIs(c.mapped_dense, c._mega_previous_source._mlp_v2_source.mapped_dense)
        self.assertEqual(c.run_component.__code__, c._mega_previous_source.run_component.__code__)
        self.assertIs(c.run_component.__globals__['execution_gate'], c.execution_gate)
        self.assertIs(c.measured_phase.__globals__['measured'], c.measured)
        self.assertFalse(c.CONTRACT['megakernel_enabled_by_default'])

    def test_real_original_1025_checkpoint_joint_callback_raw_parity(self):
        f = Fixture()
        config = Gemma4TextConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=60,
            num_kv_shared_layers=0, use_double_wide_mlp=False, hidden_activation='gelu_pytorch_tanh')
        dense = {name + '_proj': value for name, value in f.weights.items()}
        specs = {name + '_proj': value for name, value in f.specs.items()}
        gen = torch.Generator(device='cpu').manual_seed(13)
        inputs = (torch.randn((1, 1025, 8), generator=gen) / 8).to(torch.bfloat16)
        dy = (torch.randn(inputs.shape, generator=gen) / 16).to(torch.bfloat16)
        def tiny_reference(*operands, enabled):
            self.assertIs(enabled, True)
            result = c._mega_hook_source.kernel.input_vjp_pair(*operands, enabled=False)
            # Explicit CPU fixture metadata; this cannot earn an actual GPU launch.
            return (*result[:3], {'persistent_compute_launches': 1,
                'mode': 'unqualified_same_CTA_twin_GEMM_candidate', 'compiled_shared_bytes': 0})
        saved, calls, meters = [], [], []
        with patch.object(c._mega_hook_source, '_NATIVE_FORWARD', f.fake_native), \
                patch.object(c._mega_hook_source, '_PAIR_VJP', tiny_reference), \
                patch.dict(c._mega_hook_source.shared._scope, shared_native_forward=f.fake_native), \
                full_precision_bf16_reduction():
            for paired in (False, True):
                cache = f.cache(); vjp = c._mega_hook_source.original.make_mlp_cached_native_vjp(cache)
                module = c.build_mlp(config, dense, specs, vjp, lambda _: None, cache=cache, paired=paired)
                self.assertIs(module.forward.__func__, RecomputedMLP.forward)
                if not paired: self.assertIs(module._original_forward, actor_aligned_gelu_forward)
                f.calls.clear(); x = inputs.clone().requires_grad_()
                upstream = torch.nn.Parameter(torch.eye(8, dtype=torch.bfloat16))
                try:
                    with torch.autograd.graph.save_on_cpu(pin_memory=False): output = module(x.matmul(upstream))
                    output.backward(dy)
                    self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
                    saved.append((output.detach().clone(), x.grad.clone(), upstream.grad.clone(), cache.readout()))
                    calls.append(len(f.calls)); meters.append(copy.deepcopy(module._megakernel_meter))
                finally:
                    cache.clear(); self.assertTrue(cache.empty()); del module
        self.assertTrue(all(same_bytes(a,b) for a,b in zip(saved[0][:3], saved[1][:3])))
        self.assertEqual(calls[0], calls[1])  # Native forward stays gate then up.
        self.assertEqual(meters[0]['calls'], 0)
        self.assertEqual(meters[1]['calls'], meters[1]['persistent_compute_launches'])
        self.assertEqual(sorted(meters[1]['rows']), [1,1024])
        self.assertEqual((saved[0][3]['copy_calls'], saved[0][3]['hits']),
            (saved[1][3]['copy_calls'], saved[1][3]['hits']))

    def test_actual_closed_shape_prerequisite_before_resources_and_CUDA(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            out = Path(directory) / 'PERSISTENTMLPVJPSAMECTACOMPONENT5090V1'; out.mkdir()
            manifest = {'source_sha256': {'fixture':'source'}, 'component_contract': {'fixture':'contract'}}
            owner = {'invocation_id':'1'*32}
            write = lambda name,row: (out / name).write_text(json.dumps(row))
            link = lambda name: {'path':str(out/name),'sha256':c.shared.digest(out/name)}
            write('manifest.json', manifest)
            bound = {'optimizer_steps':0,'invocation_id':owner['invocation_id'],
                'manifest_sha256':c.shared.digest(out/'manifest.json'),'source_sha256':manifest['source_sha256'],
                'uuid':c._shape_close.previous.GPU5_UUID,'contract':manifest['component_contract'],
                'worker_pid':2,'worker_start_ticks':3}
            write('rank_0_started.json', bound)
            pair = {label:{'exact_equal':True,'raw_bytes_exact':True} for label in
                ('gate_input_gradient','up_input_gradient','sum_input_gradient')}
            group = {'runs':dict.fromkeys(c.ORDER,{}),'checks':{'candidate':pair,'baseline_after':pair}}
            report = {**bound,'status':'strict_component_pass','strict_component_pass':True,
                'cases':{name:group for name in ('1','1024','575')}}
            write('rank_0_result.json', report)
            terminal = {'kind':'ROOT_actual_MLP_component_terminal_v1','strict_component_qualified':True,
                'classification':'strict_component_pass','actual_exitcode':0,'original_owner':owner,
                'helper_sha256':'565e9985a18a4a26d21efd940f727586f0d169f36b21328ae34aee6797f93ae3',
                'actual_report':link('rank_0_result.json'),'original_worker_epoch_gone':True,
                'selected_GPU_apps_absent':True,'service_actions':0,'optimizer_steps':0,
                'actual_systemd_outcome':{'Result':'success','ExecMainStatus':'0'}}
            write('root_actual_natural_terminal_component_v1.json',terminal)
            lease = {'kind':'ROOT_actual_MLP_component_lease_closed_v1','original_owner':owner,
                'terminal':link('root_actual_natural_terminal_component_v1.json'),
                'ended_lease':{'id':out.name,'ended':True,'state_at_launch':'ended'}}
            write('root_actual_exact_lease_closed_v1.json',lease)
            with patch.object(c._shape_close,'immutable_inputs',return_value=(out,manifest,owner)):
                self.assertEqual(c.qualified_same_CTA_component()['result'],link('rank_0_result.json'))
                for name,row,key,value in (
                        ('root_actual_natural_terminal_component_v1.json',terminal,'helper_sha256','0'*64),
                        ('root_actual_exact_lease_closed_v1.json',lease,'ended_lease',{'id':'wrong','ended':True,'state_at_launch':'ended'}),
                        ('rank_0_result.json',report,'cases',{'1':group}),
                        ('rank_0_result.json',report,'manifest_sha256','0'*64)):
                    write(name,{**row,key:value})
                    with self.assertRaises(RuntimeError): c.qualified_same_CTA_component()
                    write(name,row)
            with patch.object(c,'qualified_same_CTA_component',side_effect=RuntimeError('held missing proof')), \
                    patch.object(p,'_resource_preflight',side_effect=AssertionError('queried resources')):
                with self.assertRaisesRegex(RuntimeError,'held missing proof'): p.live_preflight(manifest)
            with patch.object(c,'_owned_execution_gate',return_value=(manifest,{})), \
                    patch.object(c,'qualified_same_CTA_component',side_effect=RuntimeError('held missing proof')):
                with self.assertRaisesRegex(RuntimeError,'held missing proof'): c.execution_gate('CPU_fixture')

    def test_meter_fresh_cache_effective_guards_and_wrong_boundary(self):
        meter = {'calls':9,'persistent_compute_launches':9,'rows':[1024]*8+[575],
            'compiled_shared_bytes':[24576]*9,'call_API_seconds':[.1]*9}
        module = SimpleNamespace(_megakernel_meter=meter,_megakernel_enabled=True)
        with patch.object(c._mega_previous_source,'measured',return_value=({'CPU':'fixture'},{'total_seconds':1.})):
            _, timing = c.measured(module,None,None,None)
            self.assertEqual(timing['actual_megakernel'],meter)
            for change in ({'calls':8},{'persistent_compute_launches':10},{'rows':[1024]*9}):
                module._megakernel_meter = {**meter,**change}
                with self.assertRaises(RuntimeError): c.measured(module,None,None,None)
            module._megakernel_enabled=False
            module._megakernel_meter={key:0 if isinstance(value,int) else [] for key,value in meter.items()}
            self.assertEqual(c.measured(module,None,None,None)[1]['actual_megakernel']['calls'],0)
        self.assertTrue(c.CONTRACT['all_three_arms_original_cached_dense_VJP'])
        self.assertTrue(c.CONTRACT['fresh_dense_cache_per_phase'])
        self.assertEqual(c.measured_phase.__code__.co_code,c._mega_previous_source.measured_phase.__code__.co_code)
        good=c.shared.read_json(c.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as directory:
            path=Path(directory)/'CPU_wrong_boundary.json'
            for section,key,value in (('resource_request','ports',[29819]),
                    ('component_contract','length',1024),('component_contract','megakernel_enabled_by_default',True)):
                bad=copy.deepcopy(good);bad[section][key]=value;path.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError): c.preflight(path)
            bad=copy.deepcopy(good);bad['command'][-3]=str(LAB/'adapters/actual_MLP_paired_FW_BCB_component_v1.py')
            path.write_text(json.dumps(bad))
            with self.assertRaises(RuntimeError): c.preflight(path)


if __name__ == '__main__': unittest.main()
