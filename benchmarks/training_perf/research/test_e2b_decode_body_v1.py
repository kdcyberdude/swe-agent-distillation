"""CPU observer, request-binding and fail-closed owner tests; no runtime proof."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import e2b_decode_body_witness_v1 as observer
from e2b_owner_snapshot_v1 import check_owners


class Layer(nn.Module):
    def __init__(self):
        super().__init__(); self.input_layernorm = nn.LayerNorm(1536)
    def forward(self, x): return self.input_layernorm(x) + x, None


class Body(nn.Module):
    do_not_compile = True; fast_prefill_enabled = False
    def __init__(self):
        super().__init__(); self.layers = nn.ModuleList([Layer() for _ in range(35)])
        self.norm = nn.LayerNorm(1536); self.calls = 0
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        self.calls += 1; x = inputs_embeds
        for layer in self.layers: x = layer(x)[0]
        return self.norm(x)


class DecodeTests(unittest.TestCase):
    def test_resident_request_prefix_position_binding_and_negatives(self):
        prompt, generated = list(range(91)), list(range(100, 132))
        external = 'cmpl-test-0'; internal = external + '-abcd1234'
        request = SimpleNamespace(prompt_token_ids=prompt, output_token_ids=generated[:31], lora_request=None)
        runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=[internal]), requests={internal: request})
        self.assertEqual(observer.model_binding(runner, external, prompt, generated, [121]), (internal, 31))
        for positions, outputs in (([120], generated[:31]), ([121], generated[:30]), ([121], [999] + generated[1:31])):
            request.output_token_ids = outputs
            with self.assertRaises(ValueError): observer.model_binding(runner, external, prompt, generated, positions)
        request.output_token_ids = generated[:31]; request.lora_request = object()
        with self.assertRaises(ValueError): observer.model_binding(runner, external, prompt, generated, [121])

    def test_target_only_hooks_original_once_and_failed_take_restores(self):
        prompt, generated = list(range(91)), list(range(100, 132))
        external = 'cmpl-test-0'; internal = external + '-abcd1234'
        request = SimpleNamespace(prompt_token_ids=prompt, output_token_ids=[], lora_request=None)
        body = Body(); original = body.forward
        processor = SimpleNamespace(_apply_head=lambda head, x, bias: torch.zeros(1, 262144, dtype=torch.float32))
        original_head = processor._apply_head
        language = SimpleNamespace(model=body, logits_processor=processor, lm_head=SimpleNamespace(weight=None))
        worker = observer.DecodeWitness()
        worker.model_runner = SimpleNamespace(model=SimpleNamespace(language_model=language),
            input_batch=SimpleNamespace(req_ids=[internal]), requests={internal: request})
        worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(model=str(observer.ROOT / 'models/gemma-4-E2B-it')))
        fields = {'realized_head_dtype': 'torch.float32', 'realized_soft_cap': 30., 'realized_scale': 1.,
            'realized_logits_as_input': False, 'top_hf_head_dtype': 'float32', 'text_hf_head_dtype': 'float32',
            'language_hf_head_dtype': 'float32', 'head_weight_dtype': 'torch.bfloat16',
            'head_weight_shape': [262144, 1536], 'classic_runner': True, 'enforce_eager': True,
            'async_scheduling': False, 'max_model_len': 32768}
        worker.e2b_cycle_runtime_witness_v1 = lambda: fields
        factory = observer.DecodeRecorder
        with patch.object(observer, 'DecodeRecorder', side_effect=lambda **kw: factory(require_cuda=False)), \
                patch.object(observer, 'weight_sha', return_value='fixture'), patch('torch.cuda.synchronize'):
            worker.e2b_begin_decode_body(external, json.dumps(prompt), json.dumps(generated),
                str(observer.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/cpu-fixture'))
            state = worker._e2b_decode_state
            x = torch.linspace(-1, 1, 1536).to(torch.bfloat16).expand(91, -1).clone()
            baseline = original(None, torch.arange(91), inputs_embeds=x)
            before = body.calls
            observed = body(None, torch.arange(91), inputs_embeds=x)
            self.assertTrue(torch.equal(baseline, observed)); self.assertEqual(body.calls, before + 1)
            self.assertNotIn('layer0.Y', state['recorder'].arrays)
            request.output_token_ids = generated[:31]
            y = body(None, torch.tensor([121]), inputs_embeds=x[:1])
            processor._apply_head(None, y, None)
            self.assertEqual(state['target_calls'], 1); self.assertEqual(state['head_calls'], 1)
            self.assertEqual(sum(f'layer{i}.Y' in state['recorder'].arrays for i in range(35)), 35)
            self.assertTrue(torch.equal(state['recorder'].arrays['head.X'], state['recorder'].arrays['final_norm.Y']))
            worker.device = None
            with self.assertRaises(ValueError): worker.e2b_take_decode_body(external)
            self.assertEqual(body.forward, original); self.assertEqual(processor._apply_head, original_head)
            self.assertTrue(all(not layer._forward_hooks for layer in body.layers))
            self.assertIsNone(worker._e2b_decode_state)

    def test_owner_snapshot_order_exact_evidence_and_no_foreign_exemption(self):
        events = []
        baseline = {'gpus': {0: {'owners': [{'pid': 8, 'type': 'G'}]}}}
        snapshot = {'gpus': {0: {'owners': [{'pid': 8, 'type': 'G'}, {'pid': 42, 'type': 'C'}]}}}
        def sample(lab): events.append('NVML'); return snapshot
        def tree(pid): events.append('PROC'); return {1: {'ticks': 10}, 42: {'ticks': 100}}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.assertEqual(check_owners(1, (0,), baseline, output, sampler=sample, process_tree=tree)[0], snapshot)
            self.assertEqual(events, ['NVML', 'PROC']); events.clear()
            with self.assertRaises(ValueError):
                check_owners(1, (0,), baseline, output, sampler=sample, process_tree=lambda pid: {1: {'ticks': 10}})
            proof = json.loads((output / 'owner-rejection.json').read_text())
            self.assertEqual(proof['unexpected_owners'], [{'gpu': 0, 'owner': {'pid': 42, 'type': 'C'}}])
            self.assertEqual(proof['fresh_descendant_start_identities'], {'1': {'ticks': 10}})


if __name__ == '__main__': unittest.main()
