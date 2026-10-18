import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import inference_adk_qat_capture as capture


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.impl = SimpleNamespace(num_heads=1, num_kv_heads=1, head_size=2,
            scale=1., sliding_window=(511, 0), logits_soft_cap=0.)
    def forward(self, q, k, v):
        return q.clone()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parts = torch.nn.ModuleList([torch.nn.Identity() for _ in capture.TARGETS])
        self.attentions = torch.nn.ModuleList([Attention() for _ in capture.ATTENTION_TARGETS])
    def named_modules(self):
        yield '', self
        yield from ((f'native.{suffix}', part) for suffix, part in zip(capture.TARGETS, self.parts))
        yield from ((f'native.{suffix}', part) for suffix, part in zip(capture.ATTENTION_TARGETS, self.attentions))


def test_capture_ignores_short_inputs_and_keeps_an_independent_BF16_snapshot(tmp_path):
    model = Model()
    matches = capture.install_capture(model)
    assert len(matches) == 8 and not model._qat_input_capture[0]
    value = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    for part in model.parts:
        part(value[:3])
    assert not model._qat_input_capture[0]
    for part in model.parts:
        part(value)
    for part in model.attentions:
        part(value, value, value)
    value.fill_(7)
    model.parts[0](value)
    result = capture.export_capture(model, tmp_path)
    saved = load_file(tmp_path / 'projection_inputs.safetensors')
    assert set(result['tensors']) == set(saved) == set(capture.TENSOR_KEYS)
    assert set(result['attention']) == set(capture.ATTENTION_TARGETS)
    assert all(row['scale'] == 1. and row['sliding_window'] == [511, 0]
               for row in result['attention'].values())
    assert all(t.dtype == torch.bfloat16 and torch.equal(t, torch.ones_like(t)) for t in saved.values())
    assert not hasattr(model, '_qat_input_capture')
    assert all(not part._forward_pre_hooks for part in model.parts)
    assert all(not part._forward_hooks and not part._forward_pre_hooks for part in model.attentions)


def test_partial_capture_cannot_produce_a_complete_fixture(tmp_path):
    model = Model()
    capture.install_capture(model)
    model.parts[0](torch.ones((capture.ROWS, 2), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='every projection'):
        capture.export_capture(model, tmp_path)
    assert not (tmp_path / 'projection_inputs.safetensors').exists()


def test_prompt_selection_keeps_original_ids_and_excludes_grader_fields(tmp_path):
    path = tmp_path / 'prompts.jsonl'
    rows = [dict(dataset='retrieval', index=0, prompt_token_ids=[1] * capture.ROWS, answer='private'),
            dict(dataset='retrieval', index=1, prompt_token_ids=[2] * (capture.ROWS + 1), test='private')]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    selected = capture.select_prompt(path)
    assert selected == {key: rows[1][key] for key in ('dataset', 'index', 'prompt_token_ids')}
    assert not torch.cuda.is_initialized()


def test_a_missing_projection_fails_before_installing_any_hooks():
    model = Model()
    model.parts = model.parts[:-1]
    with pytest.raises(ValueError, match='Missing or ambiguous'):
        capture.install_capture(model)
    assert not hasattr(model, '_qat_input_capture')
    assert all(not part._forward_pre_hooks for part in model.parts)


def test_capture_rejects_an_unexpected_activation_precision():
    model = Model()
    capture.install_capture(model)
    with pytest.raises(ValueError, match='BF16 projection inputs'):
        model.parts[0](torch.ones((capture.ROWS, 2), dtype=torch.float32))
    assert not model._qat_input_capture[0]


@pytest.mark.parametrize('kind', ['missing_kv', 'wrong_dtype', 'wrong_rows'])
def test_attention_requires_complete_represented_BF16_keys_and_values(kind):
    model = Model()
    capture.install_capture(model)
    q = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    other = {'missing_kv': None, 'wrong_dtype': q.float(), 'wrong_rows': q[:3]}[kind]
    with pytest.raises(ValueError, match='Q/K/V'):
        model.attentions[0](q, other, q)
    assert not model._qat_input_capture[0]


def test_named_worker_extension_retains_the_captured_model_tensors(tmp_path):
    model = Model()
    worker = SimpleNamespace(model_runner=SimpleNamespace(get_model=lambda: model))
    matches = capture.CaptureWorkerExtension.install_qat_capture(worker)
    assert len(matches) == 8
    q = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    for part in model.parts:
        part(q)
    for part in model.attentions:
        part(q, q, q)
    result = capture.CaptureWorkerExtension.export_qat_capture(worker, str(tmp_path))
    assert set(result['tensors']) == set(capture.TENSOR_KEYS)
    assert not hasattr(model, '_qat_input_capture')


def test_full_attention_retains_every_chunk_in_order_including_short_tail(tmp_path):
    model = Model()
    capture.install_capture(model, capture.ROWS + 3)
    first = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    for part in model.parts:
        part(first)
    for part in model.attentions:
        part(first, first, first)
    tail = torch.full((3, 2), 7, dtype=torch.bfloat16)
    for part in model.attentions:
        part(tail, tail, tail)
    first.zero_()
    tail.zero_()
    result = capture.export_capture(model, tmp_path)
    saved = load_file(tmp_path / 'projection_inputs.safetensors')
    for name in capture.ATTENTION_TARGETS:
        assert result['attention'][name]['capture_tokens_requested'] == capture.ROWS + 3
        for part in ('q', 'k', 'v', 'output'):
            value = saved[name + '.' + part]
            assert value.shape == (capture.ROWS + 3, 2)
            assert torch.all(value[:capture.ROWS] == 1) and torch.all(value[capture.ROWS:] == 7)


def test_full_attention_refuses_missing_prompt_tail(tmp_path):
    model = Model()
    capture.install_capture(model, capture.ROWS + 3)
    value = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    for part in model.parts:
        part(value)
    for part in model.attentions:
        part(value, value, value)
    with pytest.raises(ValueError, match='Incomplete original attention'):
        capture.export_capture(model, tmp_path)
    assert not (tmp_path / 'projection_inputs.safetensors').exists()


@pytest.mark.parametrize('tokens', [True, capture.ROWS - 1, 32768])
def test_full_attention_requires_the_actual_bounded_natural_prompt_length(tokens):
    model = Model()
    with pytest.raises(ValueError, match='prompt length'):
        capture.install_capture(model, tokens)
    assert not hasattr(model, '_qat_input_capture')


def test_full_attention_refuses_extra_queries_before_capture_is_complete():
    model = Model()
    capture.install_capture(model, capture.ROWS + 3)
    value = torch.ones((capture.ROWS, 2), dtype=torch.bfloat16)
    model.attentions[0](value, value, value)
    with pytest.raises(ValueError, match='exceed'):
        model.attentions[0](value[:4], value[:4], value[:4])
