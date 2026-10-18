import math
import hashlib
import json

import pytest
import torch

from inference_adk_qat_attention_numeric import audit, reference, sha


def test_FP64_GQA_matches_independent_scalar_softcap_and_window_reference():
    q = torch.tensor([[.25, .5, -.5, 1], [1, .25, .5, -.5], [.5, -.25, 1, .5]], dtype=torch.bfloat16)
    k = torch.tensor([[1, .5], [.25, 1], [-.5, .25]], dtype=torch.bfloat16)
    v = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.bfloat16)
    metadata = dict(num_heads=2, num_kv_heads=1, head_size=2,
        scale=.75, sliding_window=[1, 0], logits_soft_cap=.5)
    rows = torch.tensor([0, 2])
    actual = reference(q, k, v, rows, metadata)
    expected = []
    for row in rows.tolist():
        values = []
        for head in range(2):
            keys = list(range(max(0, row - 1), row + 1))
            scores = [math.exp(.5 * math.tanh(.75 * sum(float(q[row, head * 2 + d])
                * float(k[t, d]) for d in range(2)) / .5)) for t in keys]
            values += [sum(score * float(v[t, d]) for score, t in zip(scores, keys))
                       / sum(scores) for d in range(2)]
        expected.append(values)
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64), atol=1e-14, rtol=1e-14)


def test_causal_window_excludes_old_and_future_values_without_default_sqrt_scaling():
    q = torch.zeros((4, 2), dtype=torch.bfloat16)
    k = torch.ones_like(q)
    v = torch.tensor([[100, 100], [2, 4], [4, 6], [100, 100]], dtype=torch.bfloat16)
    metadata = dict(num_heads=1, num_kv_heads=1, head_size=2,
        scale=1., sliding_window=[1, 0], logits_soft_cap=0.)
    actual = reference(q, k, v, torch.tensor([2]), metadata)
    torch.testing.assert_close(actual, torch.tensor([[3., 5.]], dtype=torch.float64), rtol=0, atol=0)
    metadata['sliding_window'] = [-1, -1]
    global_result = reference(q, k, v, torch.tensor([2]), metadata)
    torch.testing.assert_close(global_result, v[:3].double().mean(0, keepdim=True))
    q.fill_(1); k[2].fill_(2)
    unscaled = reference(q, k, v, torch.tensor([2]), metadata)
    weights = torch.tensor([2., 2., 4.], dtype=torch.float64).softmax(0)
    torch.testing.assert_close(unscaled, (weights[:, None] * v[:3].double()).sum(0, keepdim=True))


def test_FP64_reference_rejects_changed_activation_precision():
    q = torch.ones((4, 2), dtype=torch.bfloat16)
    metadata = dict(num_heads=1, num_kv_heads=1, head_size=2,
        scale=1., sliding_window=[511, 0], logits_soft_cap=0.)
    with pytest.raises(ValueError, match='actual BF16'):
        reference(q.float(), q, q, torch.tensor([0]), metadata)


def captured_ones(directory, tokens, *, full):
    from safetensors.torch import save_file
    directory.mkdir()
    tensors, metadata = {}, {}
    for name, window in [('local', [511, 0]), ('global', [-1, -1])]:
        metadata[name] = dict(num_heads=1, num_kv_heads=1, head_size=2,
            scale=1., sliding_window=window, logits_soft_cap=0.)
        if full:
            metadata[name]['capture_tokens_requested'] = tokens
        for part in ('q', 'k', 'v', 'output'):
            tensors[name + '.' + part] = torch.ones((tokens, 2), dtype=torch.bfloat16)
    path = directory / 'projection_inputs.safetensors'
    save_file(tensors, path)
    manifest = dict(attention=metadata, tensors={name: dict(shape=list(t.shape),
        sha256=hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()) for name, t in tensors.items()},
        tensor_file_sha256=sha(path), eager_capture=True, input_tokens=tokens)
    (directory / 'manifest.json').write_text(json.dumps(manifest))


@pytest.mark.parametrize('full', [False, True])
def test_FP64_audit_spans_the_complete_declared_prefix(tmp_path, full):
    tokens = 8195 if full else 8192
    captured_ones(tmp_path / 'capture', tokens, full=full)
    result = audit(tmp_path / 'capture', tmp_path / 'reference')
    assert result['passed']
    assert all(r['rows'][0] == 0 and r['rows'][-1] == tokens - 1 for r in result['cases'])
    assert not torch.cuda.is_initialized()


def test_full_prefix_reference_rejects_a_different_declared_original_length(tmp_path):
    captured_ones(tmp_path / 'capture', 8195, full=True)
    path = tmp_path / 'capture/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['input_tokens'] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='complete declared'):
        audit(tmp_path / 'capture', tmp_path / 'reference')
