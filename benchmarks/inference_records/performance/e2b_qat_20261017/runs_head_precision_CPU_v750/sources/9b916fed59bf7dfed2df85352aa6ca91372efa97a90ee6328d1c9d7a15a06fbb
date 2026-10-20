"""CPU controls for head capture, fixed error gates and native route restoration."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import inference_adk_qat_head_precision as operation
import inference_adk_qat_head_precision_probe_v2 as probe


class Processor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dtype, self.soft_cap, self.scale = torch.bfloat16, 30., 1.
        self.value = torch.ones((1, 262144), dtype=torch.bfloat16)

    def forward(self, head, hidden):
        return self.value


class FakeLLM:
    def __init__(self, changes=False, fail_at=None):
        self.active, self.calls, self.changes, self.fail_at = False, 0, changes, fail_at

    def reset_prefix_cache(self):
        return True

    def collective_rpc(self, method, timeout, args):
        self.active = method == 'begin_head_capture'
        return [dict(enabled=self.active, captured_rows=1)]

    def generate(self, requests, params, use_tqdm):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('original generation error')
        token = 601 if self.changes and self.active else 600
        choice = NS(token_ids=[token], finish_reason='length',
                    logprobs=[{600: NS(logprob=-.1), 601: NS(logprob=-.2)}])
        return [NS(prompt_token_ids=requests[0]['prompt_token_ids'], outputs=[choice],
                   num_cached_tokens=0, request_id=str(self.calls))]


class HeadControls(unittest.TestCase):
    def test_dtype_scope_restores_original_on_success_and_error(self):
        processor = NS(head_dtype=None)
        with operation.head_dtype(processor, torch.float32):
            self.assertIs(processor.head_dtype, torch.float32)
        self.assertIsNone(processor.head_dtype)
        with self.assertRaisesRegex(RuntimeError, 'original error'):
            with operation.head_dtype(processor, torch.float32):
                raise RuntimeError('original error')
        self.assertIsNone(processor.head_dtype)

    def test_error_gates_finiteness_and_native_comparison(self):
        reference = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)
        candidate = operation.score(reference, reference.float() + 1e-6)
        native = operation.score(reference, (reference + .02).bfloat16())
        self.assertTrue(candidate['FP32_tolerance_passed'])
        self.assertTrue(operation.no_worse(candidate, native, native))
        self.assertFalse(operation.score(reference, reference.float() + .01)['FP32_tolerance_passed'])
        with self.assertRaises(AssertionError):
            operation.score(reference, torch.full_like(reference, float('inf')))
        value = reference.bfloat16()
        self.assertEqual(operation.fingerprint(value), operation.fingerprint(value.clone()))

    def extension(self, processor, directory, draft_shared=False):
        stubs = {name: ModuleType(name) for name in ['vllm', 'vllm.model_executor',
            'vllm.model_executor.layers', 'vllm.model_executor.layers.logits_processor',
            'inference_adk_qat_mtp_query5_worker']}
        stubs['vllm.model_executor.layers.logits_processor'].LogitsProcessor = Processor
        stubs['inference_adk_qat_mtp_query5_worker'].MtpQuery5WorkerExtension = object
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location('head_capture_CPU_fixture',
                Path(probe.__file__).with_name('inference_adk_qat_head_capture_worker_v2.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            worker = module.HeadCaptureWorkerExtension()
            draft = processor if draft_shared else Processor()
            worker.model_runner = NS(get_model=lambda: NS(named_modules=lambda: [('target', processor)]),
                speculator=NS(model=NS(named_modules=lambda: [('draft', draft)])))
            worker.install_head_capture(directory)
        return worker

    def test_actual_hook_preserves_output_identity_and_persists_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            processor = Processor()
            worker = self.extension(processor, Path(temporary) / 'capture')
            head = NS(weight=NS(is_cuda=True, dtype=torch.bfloat16, shape=(262144, 1536)))
            hidden = torch.ones((1, 1536), dtype=torch.bfloat16)
            worker.begin_head_capture('case0')
            with patch.object(torch.Tensor, 'is_cuda', property(lambda tensor: True)):
                returned = processor(head, hidden)
            self.assertIs(returned, processor.value)
            self.assertTrue(torch.equal(hidden, torch.ones_like(hidden)))
            self.assertEqual(worker.end_head_capture(7)['captured_rows'], 1)
            self.assertTrue((Path(temporary) / 'capture/case0.safetensors').is_file())
            self.assertIs(processor.head_dtype, torch.bfloat16)
            self.assertIsNone(worker._head_tag)
            with self.assertRaises(AssertionError): worker.begin_head_capture('case0')

    def test_shared_target_draft_processor_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(AssertionError):
                self.extension(Processor(), Path(temporary) / 'capture', draft_shared=True)

    def cases(self):
        return [dict(dataset='gsm8k', index=index, rank=0, prompt_token_ids=[1, index]) for index in (0, 6, 12)]

    def test_actual_nine_response_schedule_and_observer_change_reporting(self):
        for changes in (False, True):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as temporary:
                result = probe.capture_cases(FakeLLM(changes=changes), self.cases(), NS, Path(temporary))
                self.assertEqual(len(result['responses']), 9)
                self.assertEqual(result['capture_token_neutral'], not changes)

    def test_original_generation_error_preserves_preceding_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, 'original generation error'):
                probe.capture_cases(FakeLLM(fail_at=2), self.cases(), NS, Path(temporary))
            self.assertEqual(len((Path(temporary) / 'model_calls.jsonl').read_text().splitlines()), 1)

    def test_exact_native_generation_head_dtype_default(self):
        path = Path(__file__).resolve().parents[2] / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/fp32_head_source_v502_cache/vllm/config/model.py'
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_get_head_dtype')
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        namespace = dict(torch=torch, current_platform=NS(supported_dtypes={torch.bfloat16, torch.float32}),
                         _STR_DTYPE_TO_TORCH_DTYPE={'float32': torch.float32, 'bfloat16': torch.bfloat16})
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[])), '<exact-native-head-dtype-resolver>', 'exec'), namespace)
        resolver = namespace['_get_head_dtype']
        self.assertIs(resolver(NS(), torch.bfloat16, 'generate'), torch.bfloat16)
        self.assertIs(resolver(NS(head_dtype='model'), torch.bfloat16, 'generate'), torch.bfloat16)
        self.assertIs(resolver(NS(head_dtype='float32'), torch.bfloat16, 'generate'), torch.float32)
        self.assertIs(resolver(NS(), torch.bfloat16, 'pooling'), torch.float32)

    def test_exact_qualified_model_binding_changes_only_capture_extension(self):
        def binding(path):
            tree = ast.parse(path.read_text())
            worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'worker')
            call = next(node for node in worker.body if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name) and node.value.func.id == 'LLM')
            namespace = dict(model=Path('/model'), assistant=Path('/reference/assistant'), LLM=lambda **kwargs: kwargs)
            exec(compile(ast.Module(body=[call], type_ignores=[]), '<actual-head-model-binding>', 'exec'), namespace)
            return namespace['llm']
        current = binding(Path(probe.__file__))
        prior = binding(Path(probe.__file__).with_name('inference_adk_qat_mtp2_prefill_witness.py'))
        self.assertEqual(current.pop('worker_extension_cls'), 'inference_adk_qat_head_capture_worker_v2.HeadCaptureWorkerExtension')
        prior.pop('worker_extension_cls')
        self.assertEqual(current, prior)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    fixtures = args.output / 'fixtures'
    fixtures.mkdir()
    tempfile.tempdir = str(fixtures)
    assert not torch.cuda.is_initialized()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(HeadControls))
    assert not torch.cuda.is_initialized()
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), GPU_initialized=False,
        native_imports_and_CUDA_tensor_guard_mocked=True), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
