"""Bounded CPU accounting/guard/cleanup and actual fresh-entry checks; no CUDA."""
import ast
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import attention_inner_FW_VJP_cuda_graph_v3 as graph
import attention_inner_FW_VJP_graph_component_v2 as driver
import launch_attention_inner_FW_VJP_graph_component_parent_v2 as parent


class Header:
    def __init__(self, shape, dtype, alias):
        self.shape, self.dtype, self.ndim = tuple(shape), dtype, len(shape)
        self.device, self.alias = torch.device('cuda', 0), alias
    def stride(self):
        result, size = [], 1
        for dim in reversed(self.shape): result.insert(0, size); size *= dim
        return tuple(result)
    def element_size(self): return 2 if self.dtype == torch.bfloat16 else 4
    def storage_offset(self): return 0
    def numel(self): return math.prod(self.shape)
    def untyped_storage(self): return SimpleNamespace(_cdata=self.alias, nbytes=lambda: self.numel() * self.element_size())
    def copy_(self, value): return self


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], ''); self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_real_capture_cap_failure_publishes_before_original_cleanup_without_replay(self):
        events = []; stream = SimpleNamespace(device=torch.device('cuda', 0), cuda_stream=12, wait_stream=lambda _: None)
        values = (Header((1, 4, 575, 512), torch.bfloat16, 1), Header((1, 1, 8767, 512), torch.float32, 2),
            Header((1, 1, 8767, 512), torch.float32, 3), Header((1, 4, 575, 512), torch.bfloat16, 4))
        results = (values[0], values[3], values[1], values[2])
        rows = [{'segment_pool_id': (1, 2), 'total_size': 200 * 2**20, 'allocated_size': 40 * 2**20,
            'active_size': 44 * 2**20, 'blocks': [
                {'state': 'active_allocated', 'size': 40 * 2**20, 'requested_size': 39 * 2**20},
                {'state': 'active_awaiting_free', 'size': 4 * 2**20, 'requested_size': 3 * 2**20},
                {'state': 'inactive', 'size': 156 * 2**20, 'requested_size': 0}]}]
        class FakeGraph:
            def capture_begin(self, **kwargs): events.append('capture_begin')
            def capture_end(self): events.append('capture_end')
            def pool(self): return (1, 2)
            def reset(self): events.append('reset')
            def replay(self): self.fail('Cap failure must precede replay')
        @contextlib.contextmanager
        def scope(*args): yield
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as temp:
            path = Path(temp) / 'accounting.json'
            def sink(row):
                self.assertNotIn('reset', events); self.assertIn('capture_end', events)
                driver.shared.new_json(path, row); events.append('durable_accounting')
            instance = graph.SingleInnerGraph(enabled=True, accounting_sink=sink)
            with patch.object(torch.cuda, 'device', side_effect=scope), patch.object(torch.cuda, 'stream', side_effect=scope), \
                    patch.object(torch.cuda, 'current_stream', return_value=stream), patch.object(torch.cuda, 'Stream', return_value=stream), \
                    patch.object(torch.cuda, 'CUDAGraph', return_value=FakeGraph()), patch.object(torch.cuda, 'synchronize'), \
                    patch.object(torch.cuda, 'get_device_capability', return_value=(12, 0)), \
                    patch.object(torch.cuda, 'mem_get_info', return_value=(2**30, 32 * 2**30)), \
                    patch.object(torch.cuda, 'memory_snapshot', return_value=rows), \
                    patch.object(torch.cuda, 'memory_allocated', return_value=100), patch.object(torch.cuda, 'memory_reserved', return_value=200), \
                    patch.object(torch.cuda, 'max_memory_allocated', return_value=300), patch.object(torch.cuda, 'max_memory_reserved', return_value=400), \
                    patch.object(torch, 'empty_strided', side_effect=lambda shape, stride, dtype, device: Header(shape, dtype, 9)), \
                    patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True), \
                    patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False), \
                    patch.dict(graph._scope, original_inner=lambda *args: results), \
                    patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'):
                with self.assertRaisesRegex(ValueError, 'fresh result256MiB cap exceeded'):
                    instance.run(*values, 8192, 0, None, 1.0)
            saved = json.loads(path.read_text())
            self.assertEqual(saved['private_pool']['reserved_bytes'], 200 * 2**20)
            self.assertEqual(saved['private_pool']['allocated_bytes'], 40 * 2**20)
            self.assertEqual(saved['private_pool']['active_bytes'], 44 * 2**20)
            self.assertEqual(saved['private_pool']['block_states']['inactive']['bytes'], 156 * 2**20)
            self.assertEqual(saved['static_stride_extent_bytes'], 40620032)
            self.assertEqual(saved['fresh_result_clone_bytes'], 40620032)
            self.assertFalse(saved['cap_would_pass']); self.assertEqual(saved['retained_and_clone_cap_bytes'], 256 * 2**20)
            self.assertEqual(saved['device_bytes']['allocated_peak'], 300)
            self.assertEqual(events[-2:], ['durable_accounting', 'reset'])
            self.assertIsNone(instance._graph); self.assertEqual(instance._static, ()); self.assertIsNone(instance._bound_execution_stream)
            self.assertEqual(instance.readout, saved)

    def test_accounting_AST_inverse_and_original_run_stream_clear_math_identity(self):
        inverse = copy.deepcopy(graph._tree); body = inverse.body[0].body[-1].body
        readout = next(n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'self.readout')
        body.remove(readout); body[:] = [n for n in body if ast.unparse(n) != 'self._publish_accounting()']; body.append(readout)
        self.assertEqual(ast.dump(inverse, include_attributes=False), ast.dump(graph._original_tree, include_attributes=False))
        self.assertIs(graph.SingleInnerGraph.run, graph.previous.SingleInnerGraph.run)
        self.assertIs(graph.SingleInnerGraph.clear, graph.previous.SingleInnerGraph.clear)
        self.assertIs(graph._scope['original_inner'], graph.base.original_inner)
        self.assertEqual(graph.base.MAX_RETAINED_AND_RESULT_BYTES, 256 * 2**20)
        q = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        layouts = graph.tensor_layouts((q, q[:, :2], q.clone()))
        self.assertEqual([r['storage_alias_index'] for r in layouts], [0, 0, 1])
        self.assertEqual(layouts[1]['storage_nbytes'], 16)
        self.assertEqual(layouts[1]['stride_extent_bytes'], 12)
        aliases = {}
        self.assertEqual(graph.tensor_layouts((q,), aliases)[0]['storage_alias_index'],
            graph.tensor_layouts((q[:, :2],), aliases)[0]['storage_alias_index'])
        json.dumps(layouts)

    def test_fresh_config_preflight_rejects_old_namespace_port_and_command(self):
        manifest, _ = driver.preflight(parent.CONFIG)
        self.assertEqual(manifest['id'], 'ATTENTIONINNERGRAPH5090V2')
        self.assertEqual(manifest['resource_request']['ports'], [29815])
        self.assertEqual(manifest['resource_request']['host_ram_peak_gib_estimate'] + manifest['resource_request']['host_ram_reserve_gib'], 8)
        self.assertTrue(manifest['component_contract']['capture_accounting_before_unchanged_guard'])
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as temp:
            path = Path(temp) / 'wrong.json'
            for edit in ('id', 'port', 'worker'):
                bad = copy.deepcopy(manifest)
                if edit == 'id': bad['id'] = 'ATTENTIONINNERGRAPH5090V1'
                elif edit == 'port': bad['resource_request']['ports'] = [29814]
                else: bad['command'][bad['command'].index(str(Path(driver.__file__).resolve()))] = str(Path(driver.previous.__file__).resolve())
                path.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError): driver.preflight(path)

    def test_effective_parent_default_dry_bindings_and_driver_inverse(self):
        config = parent.controls.load(parent.CONFIG)
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as temp:
            packet = Path(temp) / 'packet.json'
            packet.write_text(json.dumps({'CPU_tests_passed': 4, 'CUDA_initialized': False,
                'kind': 'attention_inner_FW_VJP_graph_component_v2_CPU_candidate',
                'config_sha256': parent.p.sha(parent.CONFIG), 'execution_source_sha256': config['source_sha256']}))
            output = io.StringIO()
            with patch.dict(parent.main.__globals__, PACKET=packet, live_preflight=lambda _: self.fail('Dry must not touch live resources')), \
                    patch.object(sys, 'argv', ['CPU_dry']), contextlib.redirect_stdout(output): parent.main()
            self.assertEqual(json.loads(output.getvalue())['id'], driver.IDENT)
        self.assertIs(driver.execution_gate.__globals__['preflight'], driver.preflight)
        self.assertIs(driver.run.__globals__['_run'], driver.run_component)
        self.assertIs(parent.main.__globals__['build'], parent.build)
        inverse = copy.deepcopy(driver._tree); body = inverse.body[0].body
        body[:] = [n for n in body if not isinstance(n, ast.FunctionDef) or n.name != '_accounting_sink']
        for node in ast.walk(inverse):
            if isinstance(node, ast.Call): node.keywords[:] = [k for k in node.keywords if k.arg != 'accounting_sink']
            if isinstance(node, ast.Dict):
                keep = [(k, v) for k, v in zip(node.keys, node.values) if not isinstance(k, ast.Constant)
                    or k.value not in ('graph_readout_before_clear', 'capture_accounting')]
                node.keys, node.values = [k for k,v in keep], [v for k,v in keep]
        self.assertEqual(ast.dump(inverse, include_attributes=False), ast.dump(driver._original_tree, include_attributes=False))


if __name__ == '__main__': unittest.main()
