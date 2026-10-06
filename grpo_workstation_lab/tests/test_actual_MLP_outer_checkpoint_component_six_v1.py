"""CPU construction/real owned coordinator and tiny original checkpoint body."""
import ast
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import actual_MLP_outer_checkpoint_component_six_v1 as probe


class CPU(unittest.TestCase):
    def test_01_defaults_dry_and_contract_before_torch(self):
        self.assertNotIn('torch', sys.modules)
        self.assertEqual(inspect.signature(probe.execution_gate).parameters['rank'].default, None)
        self.assertIs(probe.execution_gate.__globals__, vars(probe))
        self.assertEqual(probe.CONTRACT['expected_native_FW_calls'], [81, 54, 81])
        self.assertEqual(probe.main([])['id'], 'MLPOUTERCHECKPOINT6V1')
        self.assertEqual(probe.RESOURCE['host_ram_peak_gib_estimate'], 16)
        ast.parse(Path(probe.__file__).read_text())

    def test_02_real_main_real_owner_gate_child_and_result_publication(self):
        self.assertNotIn('torch', sys.modules)
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary)/probe.IDENT; artifact.mkdir(); output = artifact/'measurements'
            command = ['/usr/bin/python3', str(Path(probe.__file__).resolve()), '--execute', '--output', str(output)]
            owner = {'unit': probe.UNIT, 'main_pid': 123000, 'main_start_ticks': 314,
                'invocation_id': 'CPU-fixture', 'control_group': '/CPU-fixture',
                'cmdline': command, 'allowed_cmdlines': [command]}
            manifest = {'id': probe.IDENT, 'unit': probe.UNIT, 'component_contract': probe.CONTRACT,
                'resource_request': {**probe.RESOURCE, 'artifact_root': str(artifact), 'gpu_uuids': list(probe.UUIDS)},
                'source_sha256': {str(Path(probe.__file__).relative_to(probe.ROOT)): probe.digest(probe.__file__)}}
            probe.new_json(artifact/'parent_owned_v1.json', owner); probe.new_json(artifact/'manifest.json', manifest)
            probe.new_json(artifact/'parent_admission_v1.json', {'root_authorized_once': True,
                'manifest_sha256': probe.digest(artifact/'manifest.json'), 'all_selected_GPUs_released_before_launch': True})
            synthetic = {'/proc/123000/stat': '123000 (fixture) '+' '.join(['0']*19+['314']),
                '/proc/123000/cgroup': '0::/CPU-fixture', '/proc/self/cgroup': '0::/CPU-fixture',
                '/sys/fs/cgroup/CPU-fixture/memory.current': '0', '/sys/fs/cgroup/CPU-fixture/memory.peak': '0',
                '/sys/fs/cgroup/CPU-fixture/memory.max': str(24*2**30)}
            read_text, read_bytes = Path.read_text, Path.read_bytes
            def text(path, *a, **k): return synthetic[str(path)] if str(path) in synthetic else read_text(path,*a,**k)
            def data(path): return ('\0'.join(command)+'\0').encode() if str(path)=='/proc/123000/cmdline' else read_bytes(path)
            def child(argv, *, env, check):
                self.assertIn('--master-port=29850', argv)
                self.assertEqual(argv[8], str(Path(probe.__file__).resolve()))
                self.assertTrue(check); self.assertIn('--worker', argv)
                for rank in range(6):
                    probe.new_json(output/f'rank{rank}.json', {'physical_index': rank,
                        'worker_pid': 100+rank, 'worker_start_ticks': 200+rank, 'strict_component_pass': True,
                        'source_bound': True, 'optimizer_steps': 0, 'torch_peak_reserved_device_bytes': 0,
                        'manifest_sha256': probe.digest(artifact/'manifest.json'), 'invocation_id': owner['invocation_id']})
            env = {'QAT_LAB_GPU_LEASE':'1', 'CUDA_DEVICE_ORDER':'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5',
                'CUBLAS_WORKSPACE_CONFIG':':4096:8', 'INVOCATION_ID':owner['invocation_id']}
            with patch.dict(os.environ,env,clear=True), patch.object(Path,'read_text',text), \
                    patch.object(Path,'read_bytes',data), patch.object(probe.subprocess,'run',side_effect=child) as call:
                result = probe.main(command[2:])
                self.assertEqual(result['kind'], 'actual_MLP_outer_checkpoint_component_six_complete_v1')
                call.assert_called_once()
                synthetic['/proc/123000/stat'] = '123000 (fixture) '+' '.join(['0']*19+['315'])
                with self.assertRaises(ValueError): probe.owned_start(output)
            self.assertTrue((output/'result.json').exists()); self.assertNotIn('torch',sys.modules)

    def test_03_effective_outer_and_component_scope_BF16_raw_and_counts(self):
        import torch
        import test_qat_short_outer_checkpoint_MLP_v1 as old
        import qat_native_marlin_shared_host_mlp_dense_cache_v1 as cached
        before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        try:
            saved = []
            for enabled in (False, True, False):
                fixture = old.Fixture(); module = fixture.layers[0].mlp
                generator = torch.Generator().manual_seed(33)
                x = torch.randn((1,1025,8),generator=generator).to(torch.bfloat16).requires_grad_()
                dy = torch.randn(x.shape,generator=generator).to(torch.bfloat16)
                rng = torch.get_rng_state().clone()
                with patch.dict(cached.shared._scope,{'shared_native_forward':fixture.fake_native}), \
                        probe.component_mlp_scope(module,enabled):
                    with torch.autograd.graph.save_on_cpu(pin_memory=False): y=probe.outer_mlp(module,x)
                    y.backward(dy)
                saved.append((y.detach().clone(),x.grad.clone()))
                self.assertEqual(len(fixture.calls), 12 if enabled else 18)
                self.assertNotIn('forward',vars(module))
                self.assertTrue(old.exact(rng,torch.get_rng_state()))
                fixture.cache.clear(); self.assertTrue(fixture.cache.empty())
            self.assertTrue(old.exact(saved[0],saved[1]) and old.exact(saved[0],saved[2]))
            self.assertFalse(torch.cuda.is_initialized())
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=before


if __name__ == '__main__': unittest.main()
