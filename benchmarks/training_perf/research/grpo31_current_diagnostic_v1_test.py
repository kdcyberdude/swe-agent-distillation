"""Focused source/metadata/loader checks; no Torch, GPU, HTTP or services."""
import ast
import hashlib
import importlib.abc
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import grpo31_current_diagnostic_v1 as d


class DiagnosticTests(unittest.TestCase):
    def test_exact_original_recipes(self):
        actor = d.recipe('actor', 'RESUMHEADPP1CURRENTTEST', 8052)
        compactor = d.recipe('compactor', 'RESUMFROZENCURRENTTEST', 8053)
        for values, pp, port in ((actor, '1', '8052'), (compactor, '3', '8053')):
            self.assertEqual(values[values.index('--pipeline-parallel-size') + 1], pp)
            self.assertEqual(values[values.index('--port') + 1], port)
            self.assertEqual(values[values.index('--max-model-len') + 1], '32768')
            self.assertIn('--no-async-scheduling', values)
            self.assertNotIn('--lora-modules', values)
        self.assertEqual(actor[actor.index('--kv-cache-memory-bytes') + 1], '4831838208')

    def test_startup_inverse_is_original(self):
        tree, source, changes = d.actor_startup_tree()
        self.assertEqual(set(changes.values()), {1})
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value == d.ACTOR_KIND:
                n.value = 'single5090_native_current_head_actor_v1'
            if isinstance(n, ast.Constant) and n.value == 'current_diagnostic_packet_sha256':
                n.value = 'actual_single5090_capacity_sha256'
            if isinstance(n, ast.Subscript) and ast.unparse(n) == "manifest['current_diagnostic_packet']['sha256']":
                n.value = ast.parse("manifest['actual_single5090_capacity']", mode='eval').body
            if isinstance(n, ast.Expr) and ast.unparse(n).startswith('diagnostic.preflight('):
                n.value = ast.parse("geometry.capacity_gate(manifest['actual_single5090_capacity'])", mode='eval').body
        block = tree.body[-1].body[0].body
        removed = [n for n in block if isinstance(n, ast.Expr) and ast.unparse(n) == 'diagnostic.install_numeric(manifest_path)']
        self.assertEqual(len(removed), 1)
        block.remove(removed[0])
        self.assertEqual(ast.dump(tree), ast.dump(ast.parse(source.read_text())))

    def test_metadata_not_new_full_hash_and_stat_change_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); checkpoint = root / 'model.safetensors'; receipt = root / 'retained.json'
            raw = json.dumps({'tensor': {'dtype': 'BF16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
            checkpoint.write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0\0')
            d.write(receipt, dict(status='pass', original_full_hash_matches=True, sha256=d.BASE_SHA,
                model_path=str(checkpoint), current_file_identity=d.stat_identity(checkpoint), boot_id='old-test-boot'))
            witness = d.model_witness(checkpoint, receipt)
            self.assertFalse(witness['full_payload_rehashed'])
            self.assertEqual(witness['payload_bytes_read'], 0)
            self.assertEqual(witness['current_header_sha256'], hashlib.sha256(raw).hexdigest())
            checkpoint.write_bytes(checkpoint.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                d.model_witness(checkpoint, receipt)

    def test_unadmitted_packet_rejects_before_any_framework(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            d.write(path, dict(diagnostic_schema=d.SCHEMA, diagnostic_role='actor', optimizer_admission=False,
                root_authorized_once=False, GPU_input_layout='none', policy_version='base'))
            with self.assertRaisesRegex(ValueError, 'Explicit original BASE diagnostic only'):
                d.preflight(path)
            self.assertNotIn('torch', sys.modules)

    def test_numeric_wraps_existing_overlay_and_rejects_wrong_origin(self):
        prior = types.ModuleType('single5090_capacity_numeric_v3')
        prior.TARGET = 'vllm.v1.worker.gpu.model_runner'; prior.events = []
        exec('def patch_runner(module):\n    events.append(("numeric", GPU, str(OUT)))\n', prior.__dict__)
        class Original:
            def create_module(self, spec): return None
            def exec_module(self, module): prior.events.append(('overlay',))
        class Existing:
            bad = False
            def find_spec(self, name, path=None, target=None):
                if name == prior.TARGET:
                    origin = '/wrong/runner.py' if self.bad else str(d.ADAPTERS / 'vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py')
                    return types.SimpleNamespace(origin=origin, loader=Original())
        saved_meta, saved_gate, saved_prior = list(sys.meta_path), d.preflight, sys.modules.get(prior.__name__)
        try:
            sys.modules[prior.__name__] = prior
            d.preflight = lambda *a, **k: {'unit': 'grpo-lab-test.service'}
            existing = Existing(); sys.meta_path[:] = [existing]
            path = Path('/tmp/declared-fake-fixture/manifest.json')
            d.install_numeric(path)
            spec = sys.meta_path[0].find_spec(prior.TARGET)
            spec.loader.exec_module(types.SimpleNamespace())
            self.assertEqual(prior.events, [('overlay',), ('numeric', 0, str(path.parent))])
            existing.bad = True
            with self.assertRaisesRegex(ValueError, 'exact original pinned capture overlay'):
                sys.meta_path[0].find_spec(prior.TARGET)
        finally:
            sys.meta_path[:] = saved_meta; d.preflight = saved_gate
            if saved_prior is None: sys.modules.pop(prior.__name__, None)
            else: sys.modules[prior.__name__] = saved_prior

    def test_source_declares_separate_capacity_and_original_density(self):
        tree = ast.parse(Path(d.__file__).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify_call')
        text = ast.unparse(fn)
        self.assertIn('balanced_gate(diagnostic_capacity_spec', text)
        self.assertIn("'_verify_base'", text)
        self.assertIn('model_metadata_gate(spec, manifest)', text)
        original = (d.ADAPTERS / 'single5090_native_policy_verify_v1.py').read_text()
        self.assertIn("result['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True", original)
        self.assertNotIn('THRESHOLDS', text)
        self.assertNotIn('optimizer.step', text)

    def test_capacity_request_publish_and_independent_raw_gate(self):
        import grpo31_current_diagnostic_actor_v1 as worker
        sys.path.insert(0, str(d.ADAPTERS))
        import single5090_capacity_numeric_v3 as numeric
        body = numeric.request_body()
        response = dict(model=body['model'], choices=[dict(index=0, prompt_token_ids=body['prompt'],
            token_ids=[235] * 16384, logprobs=dict(token_logprobs=[-1.] * 16384), finish_reason='length')],
            usage=dict(prompt_tokens=16384, completion_tokens=16384, total_tokens=32768))
        class HTTP:
            status = 200; headers = {}
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, cap): return json.dumps(response).encode()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); manifest = root / 'manifest.json'; output = root / 'capacity'
            m = dict(diagnostic_role='actor', model_witness=dict(current_boot_id='test-current-boot'),
                resource_request=dict(ports=[8052], gpu_uuids=['GPU-TEST']))
            d.write(manifest, m)
            import os
            pid = os.getpid(); owner = dict(invocation_id='test-invocation', control_group='/')
            resident = dict(phase='load_model', sequence=0, resident_pid=pid, invocation_id=owner['invocation_id'],
                physical_gpu_index=0, visible_cuda_device=0, conservative_free_at_peak_reserved_bytes=3 * 2**30,
                reserve_bytes=2 * 2**30, text_start_layer=0, text_end_layer=60, layer_count=60,
                loaded_lora_adapter_ids=[])
            later = dict(resident, phase='execute_model', sequence=1)
            (root / 'numeric-memory-test.jsonl').write_text('\n'.join(map(json.dumps, (resident, later)))+'\n')
            with patch.object(d, 'preflight', return_value=m), patch.object(worker, 'owned', return_value=owner), \
                    patch.object(worker.urllib.request, 'urlopen', return_value=HTTP()), \
                    patch('subprocess.check_output', return_value=f'GPU-TEST, {pid}, 1000\n'):
                value = worker.request(manifest, output, capacity=True)
            self.assertEqual(value['status'], 'actual_current31b_balanced_capacity_pass')
            self.assertFalse(value['policy_density_qualified'])
            result = output / 'result.json'
            self.assertEqual(d.balanced_gate(dict(path=str(result), sha256=d.sha(result)), manifest), value)
            # Even a re-hashed producer document cannot turn bad raw allocator sequence into proof.
            snapshot = output / 'numeric-memory-snapshot.json'; rows = d.read(snapshot); rows[1]['sequence'] = 9
            snapshot.write_text(json.dumps(rows))
            value['evidence_sha256'][str(snapshot)] = d.sha(snapshot)
            result.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'Recomputed actual allocator'):
                d.balanced_gate(dict(path=str(result), sha256=d.sha(result)), manifest)
            self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
