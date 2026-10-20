"""CPU observer and exact-native dictionary-override controls."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'


class Processor(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.head_dtype, self.soft_cap, self.scale = dtype, 30., 1.
        self.value = torch.ones((1, 262144), dtype=dtype)

    def forward(self, head, hidden):
        return self.value


class RouteControls(unittest.TestCase):
    def fixture(self):
        stubs = {name: ModuleType(name) for name in ['vllm', 'vllm.model_executor',
            'vllm.model_executor.layers', 'vllm.model_executor.layers.logits_processor',
            'inference_adk_qat_mtp_query5_worker']}
        stubs['vllm.model_executor.layers.logits_processor'].LogitsProcessor = Processor
        stubs['inference_adk_qat_mtp_query5_worker'].MtpQuery5WorkerExtension = object
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location('CPU_head_route',
                Path(__file__).with_name('inference_adk_qat_mtp1_head_canonical_worker.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._canonical_verify = module.verify_head_weight
            worker = module.HeadRouteWorkerExtension()
            processor, draft_processor = Processor(torch.float32), Processor(torch.bfloat16)
            weight = NS(dtype=torch.bfloat16, shape=(262144, 1536), is_cuda=True, data_ptr=lambda: 123)
            target = NS(lm_head=NS(weight=weight), model=NS(embed_tokens=NS(weight=weight)),
                named_modules=lambda: [('target', processor)])
            draft = NS(lm_head=NS(weight=NS(dtype=torch.bfloat16, data_ptr=lambda: 456)),
                named_modules=lambda: [('draft', draft_processor)])
            config = NS(model_config=NS(dtype=torch.bfloat16, head_dtype=torch.float32,
                hf_overrides={'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}}),
                speculative_config=NS(draft_model_config=NS(head_dtype=torch.bfloat16)))
            worker.model_runner = NS(get_model=lambda: target, speculator=NS(model=draft), vllm_config=config)
            with patch.object(module, 'verify_head_weight', return_value=dict(verified=True,checkpoint_key='model.language_model.embed_tokens.weight',bytes=805306368,sha256='a'*64)):
                yield worker, processor, draft_processor, target, config

    def test_native_output_identity_and_observer_retirement(self):
        for worker, processor, draft, target, config in self.fixture():
            started = worker.head_route_runtime(True)
            self.assertTrue(started['observer_active'])
            hidden = torch.ones((1, 1536), dtype=torch.bfloat16)
            with patch.object(torch.Tensor, 'is_cuda', property(lambda value: True)):
                output = processor(target.lm_head, hidden)
            self.assertIs(output, processor.value)
            ended = worker.head_route_runtime(False)
            self.assertEqual(ended['native_target_calls'], 1)
            self.assertEqual(ended['first_native_target_call']['output_dtype'], 'torch.float32')
            self.assertEqual(ended['first_native_target_call']['input_shape'], [1, 1536])
            self.assertFalse(ended['observer_active'])
            self.assertIsNone(worker._head_route_hook)
            self.assertIs(processor.head_dtype, torch.float32)
            self.assertIs(draft.head_dtype, torch.bfloat16)
            self.assertEqual(config.model_config.hf_overrides, {'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}})
            self.assertTrue(torch.equal(hidden, torch.ones_like(hidden)))

    def test_missing_native_call_rejected(self):
        for worker, *_ in self.fixture():
            worker.head_route_runtime(True)
            with self.assertRaises(AssertionError): worker.head_route_runtime(False)

    def test_wrong_target_override_and_shared_draft_rejected(self):
        for change in ('override', 'target', 'draft', 'shared'):
            for worker, processor, draft, target, config in self.fixture():
                if change == 'override': config.model_config.hf_overrides = {}
                if change == 'target': processor.head_dtype = torch.bfloat16
                if change == 'draft': draft.head_dtype = torch.float32
                if change == 'shared': worker.model_runner.speculator.model.named_modules = lambda: [('draft', processor)]
                with self.subTest(change=change), self.assertRaises(AssertionError):
                    worker.head_route_runtime(True)

    def test_wrong_actual_tensor_dtype_and_nonfinite_rejected(self):
        for change in ('hidden', 'output', 'finite'):
            for worker, processor, draft, target, config in self.fixture():
                worker.head_route_runtime(True)
                hidden = torch.ones((1, 1536), dtype=torch.float32 if change == 'hidden' else torch.bfloat16)
                if change == 'output': processor.value = processor.value.bfloat16()
                if change == 'finite': processor.value[0, -1] = float('inf')
                with self.subTest(change=change), patch.object(torch.Tensor, 'is_cuda', property(lambda value: True)):
                    with self.assertRaises(AssertionError): processor(target.lm_head, hidden)

    def test_weight_storage_change_rejected(self):
        for worker, processor, draft, target, config in self.fixture():
            worker.head_route_runtime(True)
            target.lm_head.weight.data_ptr = lambda: 789
            with self.assertRaises(AssertionError): worker.head_route_runtime(False)

    def test_exact_native_dictionary_override_stays_target_only(self):
        path = PREP / 'head_native_binding_v761/config/speculative.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SpeculativeConfig')
        function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'compose_draft_hf_overrides')
        function.decorator_list = []
        native_draft_transform = lambda config: config
        namespace = dict(SpeculativeConfig=NS(hf_config_override=native_draft_transform))
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[])), '<exact-native-draft-override>', 'exec'), namespace)
        self.assertIs(namespace['compose_draft_hf_overrides']({'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}}), native_draft_transform)

    def test_native_witness_inverse_and_exact_model_keywords(self):
        derivation = json.loads((PREP / 'MTP1_head_canonical_route_v502_cache/witness_derivation.json').read_text())
        candidate, original = [Path(derivation[key]).read_text() for key in ('candidate_source', 'original_source')]
        inverted = candidate
        for change in reversed(derivation['exact_replacements']):
            self.assertEqual(inverted.count(change['after']), 1)
            inverted = inverted.replace(change['after'], change['before'])
        self.assertEqual(inverted, original)
        def keywords(source):
            tree = ast.parse(source)
            worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'worker')
            binding = next(node for node in worker.body if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'LLM')
            namespace = dict(LLM=lambda **values: values, model=Path('/model'), assistant=Path('/reference/assistant'))
            exec(compile(ast.Module(body=[binding], type_ignores=[]), '<actual-head-route-binding>', 'exec'), namespace)
            return namespace['llm']
        a, b = keywords(original), keywords(candidate)
        self.assertEqual(b.pop('hf_overrides'), {'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}})
        self.assertEqual(b.pop('worker_extension_cls'), 'inference_adk_qat_mtp1_head_canonical_worker.HeadRouteWorkerExtension')
        a.pop('worker_extension_cls')
        self.assertEqual(a, b)


    def test_distinct_embedding_weight_object_is_not_a_head_value_failure(self):
        for worker, processor, draft, target, config in self.fixture():
            target.model.embed_tokens.weight = NS(dtype=torch.bfloat16, shape=(262144,1536), data_ptr=lambda:321)
            result = worker.head_route_runtime(True)
            self.assertTrue(result['canonical_head_weight_verified'])
            self.assertFalse(result['head_embedding_same_object'])
            self.assertFalse(result['head_embedding_same_data_ptr'])

    def test_exact_canonical_BF16_values_and_changed_bytes_or_dtype(self):
        import tempfile
        from safetensors.torch import save_file
        for worker, *_ in self.fixture():
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'head.safetensors'
                canonical = torch.arange(6,dtype=torch.bfloat16).reshape(2,3)
                save_file({'model.language_model.embed_tokens.weight':canonical},path)
                result = self._canonical_verify(canonical.clone(),path)
                self.assertTrue(result['verified'])
                changed = canonical.clone();changed[0,0] = 1
                for value in (changed,canonical.float()):
                    with self.subTest(dtype=value.dtype), self.assertRaises(AssertionError):
                        self._canonical_verify(value,path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not torch.cuda.is_initialized()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RouteControls))
    assert not torch.cuda.is_initialized()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),
        tests=result.testsRun, errors=len(result.errors), failures=len(result.failures), GPU_initialized=False,
        native_imports_and_CUDA_guard_mocked=True)) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
