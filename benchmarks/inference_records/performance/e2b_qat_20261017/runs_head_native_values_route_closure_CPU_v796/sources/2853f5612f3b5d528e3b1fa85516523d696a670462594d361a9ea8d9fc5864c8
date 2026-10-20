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
                Path(__file__).with_name('inference_adk_qat_head_route_worker_v3.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            worker = module.HeadRouteWorkerExtension()
            worker._CPU_real_weight_validator = module.check_native_weights
            module.check_native_weights = lambda head, embedding, expected: dict(
                head_weight_sha256=expected, embedding_weight_sha256=expected,
                same_tensor_object=head is embedding, same_storage_pointer=head.data_ptr() == embedding.data_ptr())
            processor, draft_processor = Processor(torch.float32), Processor(torch.bfloat16)
            weight = NS(dtype=torch.bfloat16, shape=(262144, 1536), is_cuda=True, data_ptr=lambda: 123)
            target = NS(lm_head=NS(weight=weight), model=NS(embed_tokens=NS(weight=weight)),
                named_modules=lambda: [('target', processor)])
            draft = NS(lm_head=NS(weight=NS(dtype=torch.bfloat16, data_ptr=lambda: 456)),
                named_modules=lambda: [('draft', draft_processor)])
            config = NS(model_config=NS(dtype=torch.bfloat16, head_dtype=torch.float32,
                hf_overrides={'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}},
                hf_config=NS(head_dtype='float32', text_config=NS(head_dtype='float32'))),
                speculative_config=NS(draft_model_config=NS(head_dtype=torch.bfloat16)))
            worker.model_runner = NS(get_model=lambda: target, speculator=NS(model=draft), vllm_config=config)
            yield worker, processor, draft_processor, target, config

    def test_native_output_identity_and_observer_retirement(self):
        for worker, processor, draft, target, config in self.fixture():
            started = worker.head_route_runtime(True, '0' * 64)
            self.assertTrue(started['observer_active'])
            hidden = torch.ones((1, 1536), dtype=torch.bfloat16)
            with patch.object(torch.Tensor, 'is_cuda', property(lambda value: True)):
                output = processor(target.lm_head, hidden)
            self.assertIs(output, processor.value)
            ended = worker.head_route_runtime(False, '0' * 64)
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
            worker.head_route_runtime(True, '0' * 64)
            with self.assertRaises(AssertionError): worker.head_route_runtime(False, '0' * 64)

    def test_wrong_target_override_and_shared_draft_rejected(self):
        for change in ('override', 'target', 'draft', 'shared'):
            for worker, processor, draft, target, config in self.fixture():
                if change == 'override': config.model_config.hf_overrides = {}
                if change == 'target': processor.head_dtype = torch.bfloat16
                if change == 'draft': draft.head_dtype = torch.float32
                if change == 'shared': worker.model_runner.speculator.model.named_modules = lambda: [('draft', processor)]
                with self.subTest(change=change), self.assertRaises(AssertionError):
                    worker.head_route_runtime(True, '0' * 64)

    def test_wrong_actual_tensor_dtype_and_nonfinite_rejected(self):
        for change in ('hidden', 'output', 'finite'):
            for worker, processor, draft, target, config in self.fixture():
                worker.head_route_runtime(True, '0' * 64)
                hidden = torch.ones((1, 1536), dtype=torch.float32 if change == 'hidden' else torch.bfloat16)
                if change == 'output': processor.value = processor.value.bfloat16()
                if change == 'finite': processor.value[0, -1] = float('inf')
                with self.subTest(change=change), patch.object(torch.Tensor, 'is_cuda', property(lambda value: True)):
                    with self.assertRaises(AssertionError): processor(target.lm_head, hidden)

    def test_weight_storage_change_rejected(self):
        for worker, processor, draft, target, config in self.fixture():
            worker.head_route_runtime(True, '0' * 64)
            target.lm_head.weight.data_ptr = lambda: 789
            with self.assertRaises(AssertionError): worker.head_route_runtime(False, '0' * 64)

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
        derivation = json.loads((PREP / 'head_native_binding_v761/witness_derivation_v790.json').read_text())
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
        self.assertEqual(b.pop('worker_extension_cls'), 'inference_adk_qat_head_route_worker_v3.HeadRouteWorkerExtension')
        a.pop('worker_extension_cls')
        self.assertEqual(a, b)

    def test_exact_weight_values_allow_separate_storage_and_reject_changes(self):
        from inference_adk_qat_head_precision import fingerprint
        for worker, *_ in self.fixture():
            check = worker._CPU_real_weight_validator
            head = torch.arange(32, dtype=torch.bfloat16).reshape(2, 16)
            embedding = head.clone()
            expected = fingerprint(head)
            state = check(head, embedding, expected)
            self.assertFalse(state['same_tensor_object'])
            self.assertFalse(state['same_storage_pointer'])
            self.assertEqual(state['head_weight_sha256'], expected)
            self.assertTrue(check(head, head, expected)['same_storage_pointer'])
            embedding[0, 0] = 1
            with self.assertRaises(AssertionError): check(head, embedding, expected)
            with self.assertRaises(AssertionError): check(head.float(), head.float(), expected)
            with self.assertRaises(AssertionError): check(head, head, '0' * 64)

    def test_native_nested_merge_and_submodel_route_reproduce_root_failure(self):
        import copy
        from dataclasses import dataclass, replace
        from transformers import PretrainedConfig

        model_tree = ast.parse((PREP / 'fp32_head_source_v502_cache/vllm/config/model.py').read_text())
        model_class = next(node for node in model_tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelConfig')
        functions = [node for node in model_class.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('_update_nested', '_apply_dict_overrides')]
        functions += [node for node in model_tree.body if isinstance(node, ast.FunctionDef) and node.name == '_get_head_dtype']
        nested_tree = ast.parse((PREP / 'head_native_binding_v761/nested_config_source_v775/config/vllm.py').read_text())
        nested_class = next(node for node in nested_tree.body if isinstance(node, ast.ClassDef) and node.name == 'VllmConfig')
        functions += [node for node in nested_class.body if isinstance(node, ast.FunctionDef) and node.name == 'with_hf_config']
        self.assertEqual(len(functions), 4)
        namespace = dict(copy=copy, replace=replace, torch=torch,
            current_platform=NS(supported_dtypes={torch.bfloat16, torch.float32}),
            _STR_DTYPE_TO_TORCH_DTYPE={'float32': torch.float32, 'bfloat16': torch.bfloat16})
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *functions], type_ignores=[])), '<exact-native-nested-model-route>', 'exec'), namespace)
        merge = type('NativeMerge', (), {name: namespace[name] for name in ('_update_nested', '_apply_dict_overrides')})()
        payload = json.loads((PREP / 'head_native_binding_v761/native_test_config_v777.json').read_text())

        @dataclass
        class ModelState:
            hf_config: object
            is_multimodal_model: bool = True

            def get_model_arch_config(self):
                return dict(unchanged_fixture_architecture=True)

        @dataclass
        class ConfigState:
            model_config: object

        resolver = namespace['_get_head_dtype']
        for nested, expected in [(False, torch.bfloat16), (True, torch.float32)]:
            root = PretrainedConfig(tie_word_embeddings=payload['tie_word_embeddings'])
            root.text_config = PretrainedConfig(**payload['text_config'])
            root.head_dtype = 'float32'
            before = copy.deepcopy(root.text_config.to_dict())
            if nested:
                merge._apply_dict_overrides(root, {'text_config': {'head_dtype': 'float32'}})
            converted = namespace['with_hf_config'](ConfigState(ModelState(root)), root.text_config,
                architectures=['Gemma4ForCausalLM'])
            self.assertIs(resolver(root, torch.bfloat16, 'generate'), torch.float32)
            self.assertIs(resolver(converted.model_config.hf_config, torch.bfloat16, 'generate'), expected)
            self.assertEqual(converted.model_config.hf_config.hidden_size, 1536)
            self.assertEqual(converted.model_config.hf_config.vocab_size, 262144)
            after = root.text_config.to_dict()
            if nested:
                self.assertEqual(after.pop('head_dtype'), 'float32')
            self.assertEqual(before, after)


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
        native_imports_and_CUDA_guard_mocked=True,
        full_weight_hashes_mocked_only_in_observer_fixture=True)) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
