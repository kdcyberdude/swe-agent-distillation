"""CPU hook/API negatives; fixtures do not earn actual runtime witnesses."""
import json
import ast
import io
import tempfile
import urllib.error
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from e2b_actor_body_witness_v3 import Recorder, binding, BodyWitness, ROOT, observe_forward
from e2b_actor_body_trace_v3 import echo_parse, retain_http_error


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(4, 4, bias=False)) for _ in range(35)])
        for layer in self.layers:
            layer.input_layernorm = nn.LayerNorm(4)
            layer.forward = lambda x, layer=layer: layer[0](layer.input_layernorm(x))
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return self.norm(x)


class Tests(unittest.TestCase):
    def test_hooks_capture_actual_values_and_restore(self):
        model = Body(); recorder = Recorder(3, 1, require_cuda=False); recorder.install(model)
        inputs = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        with torch.no_grad(): output = model(inputs)
        recorder.close()
        self.assertTrue(torch.equal(recorder.arrays['layer0.input_norm.X'], inputs[0]))
        self.assertTrue(torch.equal(recorder.arrays['final_norm.Y'], output[0]))
        self.assertEqual(sum(k.startswith('layer') and k.endswith('.Y') for k in recorder.arrays), 36)
        self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules()))

    def test_actual_scope_rejects_cpu_before_any_runtime_claim(self):
        recorder = Recorder(3, 1, require_cuda=True)
        with self.assertRaisesRegex(ValueError, 'Actual CUDA'): recorder.retain('X', torch.ones(3, 4))

    def test_binding_rejects_other_prompt_adapter_and_internal_id(self):
        req = SimpleNamespace(prompt_token_ids=[2, 3], lora_request=None)
        runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=['cmpl-fixed-0-1234abcd']), requests={'cmpl-fixed-0-1234abcd': req})
        self.assertEqual(binding(runner, 'cmpl-fixed-0', [2, 3]), 'cmpl-fixed-0-1234abcd')
        for ids in ([3, 2], [2]):
            with self.assertRaises(ValueError): binding(runner, 'cmpl-fixed-0', ids)
        req.lora_request = object()
        with self.assertRaises(ValueError): binding(runner, 'cmpl-fixed-0', [2, 3])
        req.lora_request = None
        with self.assertRaises(ValueError): binding(runner, 'cmpl-other-0', [2, 3])

    def test_installed_echo_zero_schema_and_score_shift(self):
        body = {'model': 'base', 'prompt': [2, 3, 4]}
        scores = [None, -.3, -.4]
        response = {'model': 'base', 'choices': [{'prompt_token_ids': [2, 3, 4],
            'logprobs': {'tokens': ['token_id:2', 'token_id:3', 'token_id:4'], 'token_logprobs': scores},
            'prompt_logprobs': [None, {'3': {'logprob': -.3}}, {'4': {'logprob': -.4}}]}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 1}}
        self.assertEqual(echo_parse(body, response), scores)
        response['choices'][0]['prompt_logprobs'][2]['4']['logprob'] = -.5
        with self.assertRaisesRegex(ValueError, 'Independent prompt'): echo_parse(body, response)

    def test_realized_head_dtype_and_lifecycle_interface(self):
        class Processor:
            head_dtype, soft_cap, scale, logits_as_input = torch.bfloat16, 30., 1., False
        processor = Processor()
        worker = SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(model=str(ROOT / 'models/gemma-4-E2B-it'), hf_config=SimpleNamespace(head_dtype='float32'))),
            model_runner=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(model=Body(), logits_processor=processor))))
        body = worker.model_runner.model.language_model.model
        body.do_not_compile, body.fast_prefill_enabled = True, False
        with patch('e2b_actor_body_witness_v3.retain_realized_fields') as retain:
            with self.assertRaisesRegex(ValueError, 'Realized actor FP32'):
                BodyWitness.e2b_begin_body_witness(worker, 'cmpl-fixed-0', json.dumps(list(range(123))),
                    str(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/cpu-fixture/worker'), 121)
            self.assertEqual(retain.call_args.args[1]['realized_head_dtype'], 'torch.bfloat16')
            self.assertEqual(retain.call_args.args[1]['top_hf_head_dtype'], 'float32')
        # The installed API exposes private projection BEFORE softcap, so this
        # wrapper's positional signature must match the pinned installed source.
        import ast
        path = Path(__file__).parents[2] / '.venv/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py'
        tree = ast.parse(path.read_text())
        fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_apply_head')
        self.assertEqual([arg.arg for arg in fn.args.args], ['self', 'lm_head', 'hidden_states', 'embedding_bias'])

    def test_installed_nested_override_preserves_config_and_reaches_head(self):
        from transformers import AutoConfig, PretrainedConfig
        path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/model.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelConfig')
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('_update_nested', '_apply_dict_overrides')]
        getter = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_get_head_dtype')
        subset = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
            ast.ClassDef(name='CopiedInstalled', bases=[], keywords=[], body=methods, decorator_list=[]), getter], type_ignores=[])
        scope = {'PretrainedConfig': PretrainedConfig, 'torch': torch,
            '_STR_DTYPE_TO_TORCH_DTYPE': {'float32': torch.float32},
            'current_platform': SimpleNamespace(supported_dtypes=[torch.float32, torch.bfloat16])}
        exec(compile(ast.fix_missing_locations(subset), str(path), 'exec'), scope)
        config = AutoConfig.from_pretrained(ROOT / 'models/gemma-4-E2B-it', local_files_only=True)
        config.update({'head_dtype': 'float32'})
        before = config.text_config.to_dict()
        self.assertEqual(scope['_get_head_dtype'](config.text_config, torch.bfloat16, 'generate'), torch.bfloat16)
        scope['CopiedInstalled']()._apply_dict_overrides(config, {'text_config': {'head_dtype': 'float32'}})
        self.assertIsInstance(config.text_config, PretrainedConfig)
        after = config.text_config.to_dict(); self.assertEqual(after.pop('head_dtype'), 'float32')
        self.assertEqual(after, before)
        self.assertEqual(scope['_get_head_dtype'](config.text_config, torch.bfloat16, 'generate'), torch.float32)

    def test_HTTP_error_raw_body_is_retained(self):
        raw = b'{"detail":"realized head torch.bfloat16"}'
        error = urllib.error.HTTPError('http://127.0.0.1/local', 500, 'Internal Server Error', {}, io.BytesIO(raw))
        with tempfile.TemporaryDirectory() as directory:
            retain_http_error(Path(directory), '/collective_rpc', {'method': 'begin'}, error)
            evidence = json.loads((Path(directory) / 'http-error-0.json').read_text())
            self.assertEqual(evidence['response_utf8'].encode(), raw)
            self.assertEqual(evidence['status'], 500)
            self.assertEqual(evidence['request'], {'method': 'begin'})

    def test_installed_eager_call_bypasses_module_hook_but_forward_observer_restores(self):
        path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/compilation/decorators.py'
        tree = ast.parse(path.read_text())
        owner = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_support_torch_compile')
        call = next(n for n in ast.walk(owner) if isinstance(n, ast.FunctionDef) and n.name == '__call__')
        subset = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), call], type_ignores=[])
        scope = {'torch': torch}; exec(compile(ast.fix_missing_locations(subset), str(path), 'exec'), scope)
        class EagerBody(Body): pass
        EagerBody.__call__ = scope['__call__']
        body = EagerBody(); body.do_not_compile = True
        inputs = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        with torch.no_grad(): expected = body(inputs)
        old_method = body.forward; calls, skipped_hooks = [], []
        hook = body.register_forward_pre_hook(lambda *args: skipped_hooks.append(1))
        restore = observe_forward(body, lambda module, args, kwargs: calls.append((module, args, kwargs)))
        recorder = Recorder(3, 1, require_cuda=False); recorder.install(body)
        with torch.no_grad(): actual = body(inputs)
        restore(); recorder.close(); hook.remove()
        self.assertEqual(len(calls), 1); self.assertEqual(skipped_hooks, [])
        self.assertTrue(torch.equal(actual, expected)); self.assertEqual(body.forward, old_method)
        self.assertTrue(all(f'layer{i}.Y' in recorder.arrays for i in range(35)))
        self.assertTrue(torch.equal(recorder.arrays['final_norm.Y'], actual[0]))


if __name__ == '__main__': unittest.main()
