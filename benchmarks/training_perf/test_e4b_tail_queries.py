from copy import deepcopy
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4b_tail_queries import binding, query_start


class LoRA(torch.nn.Module):
    def __init__(self, input_width, output_width):
        super().__init__()
        self.register_buffer('weight', torch.randn(output_width, input_width, dtype=torch.float64) * .1)
        self.a = torch.nn.Parameter(torch.randn(2, input_width, dtype=torch.float64) * .1)
        self.b = torch.nn.Parameter(torch.randn(output_width, 2, dtype=torch.float64) * .1)

    def forward(self, x):
        return F.linear(x, self.weight) + F.linear(F.linear(x, self.a), self.b)


def rotary(x, cosine, sine):
    first, second = x.chunk(2, dim=-1)
    return x * cosine[:, None] + torch.cat((-second, first), dim=-1) * sine[:, None]


class Decoder(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        window = None if index % 6 == 5 else 3
        self.self_attn = SimpleNamespace(is_kv_shared_layer=index >= 24,
            layer_type='full_attention' if window is None else 'sliding_attention', sliding_window=window)
        self.q = LoRA(4, 4)
        self.o = LoRA(4, 4)
        self.gate = LoRA(4, 6)
        self.up = LoRA(4, 6)
        self.down = LoRA(6, 4)
        self.register_buffer('ple_gate', torch.randn(2, 4, dtype=torch.float64) * .1)
        self.register_buffer('ple_projection', torch.randn(4, 2, dtype=torch.float64) * .1)
        self.seen = []

    def forward(self, hidden_states, per_layer_input=None, *, shared_kv_states,
                position_embeddings, attention_mask=None, position_ids=None,
                past_key_values=None, is_causal=True, **kwargs):
        batch, length, _ = hidden_states.shape
        key, value = shared_kv_states[self.self_attn.layer_type]
        self.seen.append((length, key.shape[-2], attention_mask, position_ids.detach().clone()))
        q = self.q(hidden_states).reshape(batch, length, 2, 2).transpose(1, 2)
        q = rotary(q, *position_embeddings)
        attention = F.scaled_dot_product_attention(q, key.expand(-1, 2, -1, -1),
            value.expand(-1, 2, -1, -1), attn_mask=attention_mask,
            is_causal=is_causal and attention_mask is None, scale=1.)
        attention = attention.transpose(1, 2).reshape(batch, length, 4)
        x = hidden_states + self.o(attention)
        x = x + self.down(F.gelu(self.gate(x), approximate='tanh') * self.up(x))
        if per_layer_input is not None:
            x = x + F.linear(torch.tanh(F.linear(x, self.ple_gate)) * per_layer_input, self.ple_projection)
        return x


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(101)
        self.k = LoRA(4, 2)
        self.v = LoRA(4, 2)
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([Decoder(i) for i in range(42)])
        self.register_buffer('head', torch.randn(7, 4, dtype=torch.float64) * .2)


def arguments(model, x, ple, window):
    length = x.shape[1]
    position_ids = torch.arange(11, 11 + length)[None].expand(x.shape[0], -1)
    angles = position_ids.to(x.dtype)[..., None].expand(-1, -1, 2) * .13
    cosine, sine = angles.cos(), angles.sin()
    key = rotary(model.k(x).reshape(x.shape[0], length, 1, 2).transpose(1, 2), cosine, sine)
    value = model.v(x).reshape(x.shape[0], length, 1, 2).transpose(1, 2)
    masks = None
    if window is not None:
        positions = torch.arange(length)
        masks = ((positions[:, None] >= positions[None]) &
                 (positions[:, None] - positions[None] < window))[None, None]
    return dict(shared_kv_states={'full_attention': (key, value), 'sliding_attention': (key, value)},
        position_embeddings=(cosine, sine), attention_mask=masks, position_ids=position_ids)


def loss(model, hidden, labels):
    logits = F.linear(hidden, model.head)
    return F.cross_entropy(logits[:, :-1].reshape(-1, 7), labels[:, 1:].reshape(-1), ignore_index=-100)


def run(model, x, ple, labels, layer, cut, checkpoint_mode=None):
    decoder = model.model.language_model.layers[layer]
    kwargs = arguments(model, x, ple, decoder.self_attn.sliding_window)
    kwargs['e4b_tail_query_start'] = cut
    if checkpoint_mode is None:
        hidden = decoder(x, ple, **kwargs)
    else:
        # Same call boundary as GradientCheckpointingLayer: kwargs are bound per request.
        hidden = checkpoint(partial(decoder, **kwargs), x, ple, use_reentrant=checkpoint_mode)
    return hidden, loss(model, hidden, labels)


@pytest.mark.parametrize('layer', [24, 29])
@pytest.mark.parametrize('cut', [0, 1, 4, 7])
@pytest.mark.parametrize('checkpoint_mode', [None, False, True])
def test_suffix_loss_and_all_input_kv_and_adapter_gradients(layer, cut, checkpoint_mode):
    native = Fixture()
    candidate = deepcopy(native)
    torch.manual_seed(13)
    native_x = torch.randn(1, 9, 4, dtype=torch.float64, requires_grad=True)
    actual_x = native_x.detach().clone().requires_grad_()
    native_ple = torch.randn(1, 9, 2, dtype=torch.float64, requires_grad=True)
    actual_ple = native_ple.detach().clone().requires_grad_()
    labels = torch.arange(9)[None] % 7
    labels[:, :cut + 1] = -100
    expected, expected_loss = run(native, native_x, native_ple, labels, layer, 0, checkpoint_mode)
    expected_loss.backward()
    with binding(candidate, enabled=True) as report:
        actual, actual_loss = run(candidate, actual_x, actual_ple, labels, layer, cut, checkpoint_mode)
        torch.testing.assert_close(actual[:, cut:], expected[:, cut:], rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-11, atol=1e-13)
        actual_loss.backward()
        counters = report['layers'][f'model.language_model.layers.{layer}']
        assert counters['forward_pruned_rows'] == cut
        assert counters['forward_suffix_rows'] == 9 - cut
        window = candidate.model.language_model.layers[layer].self_attn.sliding_window
        assert counters['forward_pruned_causal_pairs'] == sum(
            min(i + 1, window) if window is not None else i + 1 for i in range(cut))
        assert counters.get('replay_calls', 0) == int(checkpoint_mode is not None)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual[:, :cut], actual_x[:, :cut], rtol=0, atol=0)
    for a, b in [(actual_x, native_x), (actual_ple, native_ple),
                 *zip(candidate.parameters(), native.parameters())]:
        assert (a.grad is None) == (b.grad is None)
        if b.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-12)
    for length, key_length, mask, positions in candidate.model.language_model.layers[layer].seen:
        assert length == 9 - cut and key_length == 9
        assert positions.tolist() == [list(range(11 + cut, 20))]
        if cut:
            assert mask.shape[-2:] == (9 - cut, 9)


@pytest.mark.parametrize('checkpoint_mode', [False, True])
def test_request_cut_survives_later_forward_before_checkpoint_replay(checkpoint_mode):
    model = Fixture()
    pending = []
    with binding(model, enabled=True) as report:
        for cut in [2, 5]:
            x = torch.randn(1, 9, 4, dtype=torch.float64, requires_grad=True)
            ple = torch.randn(1, 9, 2, dtype=torch.float64, requires_grad=True)
            labels = torch.arange(9)[None] % 7
            labels[:, :cut + 1] = -100
            _, value = run(model, x, ple, labels, 24, cut, checkpoint_mode)
            pending.append(value)
        sum(pending).backward()
        counts = report['layers']['model.language_model.layers.24']
        assert counts['forward_pruned_rows'] == counts['replay_pruned_rows'] == 7
        assert counts['forward_calls'] == counts['replay_calls'] == 2
    assert [row[0] for row in model.model.language_model.layers[24].seen] == [7, 4, 4, 7]


def test_control_toggles_same_model_and_binding_restores_forward():
    model = Fixture()
    decoder = model.model.language_model.layers[24]
    assert 'forward' not in decoder.__dict__
    x = torch.randn(1, 9, 4, dtype=torch.float64)
    ple = torch.randn(1, 9, 2, dtype=torch.float64)
    labels = torch.arange(9)[None] % 7
    labels[:, :5] = -100
    control = {'enabled': False}
    with binding(model, enabled=True, control=control) as report:
        before, before_loss = run(model, x, ple, labels, 24, 4)
        control['enabled'] = True
        actual, actual_loss = run(model, x, ple, labels, 24, 4)
        control['enabled'] = False
        after, after_loss = run(model, x, ple, labels, 24, 4)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        torch.testing.assert_close(before[:, 4:], actual[:, 4:], rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(before_loss, actual_loss, rtol=1e-11, atol=1e-13)
        assert before_loss == after_loss
        assert report is control
        assert report['layers']['model.language_model.layers.24']['forward_pruned_rows'] == 4
    assert 'forward' not in decoder.__dict__


def test_same_model_control_preserves_complete_gradient_gate():
    model = Fixture()
    x = torch.randn(1, 9, 4, dtype=torch.float64, requires_grad=True)
    ple = torch.randn(1, 9, 2, dtype=torch.float64, requires_grad=True)
    labels = torch.arange(9)[None] % 7
    labels[:, :5] = -100
    gradients = []
    with binding(model, enabled=True) as report:
        for enabled in [False, True, False]:
            report['enabled'] = enabled
            model.zero_grad(set_to_none=True)
            x.grad = ple.grad = None
            _, value = run(model, x, ple, labels, 29, 4)
            value.backward()
            gradients.append([None if p.grad is None else p.grad.clone()
                              for p in [x, ple, *model.parameters()]])
        for candidate in gradients[1:]:
            for a, b in zip(candidate, gradients[0]):
                assert (a is None) == (b is None)
                if b is not None:
                    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('slot', ['_old_forward', '_unsloth_forward'])
def test_binding_preserves_existing_dispatch_hook_and_body_slot(slot):
    model = Fixture()
    decoder = model.model.language_model.layers[24]
    original = decoder.forward
    setattr(decoder, slot, original)
    if slot == '_old_forward':
        decoder._hf_hook = object()
    calls = []
    def dispatch(*args, **kwargs):
        calls.append(True)
        return getattr(decoder, slot)(*args, **kwargs)
    decoder.forward = dispatch
    x = torch.randn(1, 9, 4, dtype=torch.float64)
    ple = torch.randn(1, 9, 2, dtype=torch.float64)
    labels = torch.arange(9)[None] % 7
    labels[:, :5] = -100
    with binding(model, enabled=True):
        run(model, x, ple, labels, 24, 4)
        assert decoder.forward is dispatch
        assert decoder.seen[-1][0] == 5
    assert getattr(decoder, slot) is original
    assert decoder.forward is dispatch and calls == [True]


@pytest.mark.parametrize('layer', [24, 29])
def test_existing_float_masks_preserve_all_key_columns(layer):
    model = Fixture()
    decoder = model.model.language_model.layers[layer]
    x = torch.randn(1, 9, 4, dtype=torch.float64)
    ple = torch.randn(1, 9, 2, dtype=torch.float64)
    kwargs = arguments(model, x, ple, decoder.self_attn.sliding_window)
    positions = torch.arange(9)
    mask = kwargs['attention_mask']
    if mask is None:
        mask = (positions[:, None] >= positions[None])[None, None]
    mask = torch.where(mask, 0., -torch.inf).to(torch.float64)
    kwargs['attention_mask'] = mask
    expected = decoder(x, ple, **kwargs)
    with binding(model, enabled=True):
        actual = decoder(x, ple, e4b_tail_query_start=4, **kwargs)
    torch.testing.assert_close(actual[:, 4:], expected[:, 4:], rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(decoder.seen[-1][2], mask[..., 4:, :], rtol=0, atol=0)


@pytest.mark.parametrize('labels,mask,expected', [
    ([[-100, -100, 2, 3]], None, 1),
    ([[-100, -100, 2, 3]], [[1, 1, 1, 1]], 1),
    ([[-100, 1, 2, 3]], None, 0),
    ([[-100, -100, -100, -100]], None, 0),
    ([[-100, 1, -100, 3]], None, 0),
    ([[-100, -100, 2, -100]], None, 0),
    ([[-100, -100, 2, 3]], [[1, 1, 1, 0]], 0),
    ([[-100, -100, 2, 3], [-100, -100, 2, 3]], None, 0),
])
def test_query_cut_requires_one_unpadded_contiguous_supervised_suffix(labels, mask, expected):
    assert query_start(torch.tensor(labels), None if mask is None else torch.tensor(mask)) == expected


def test_unsupported_request_metadata_does_not_enable_pruning():
    assert query_start(None) == 0
    labels = torch.tensor([[-100, -100, 2, 3]])
    assert query_start(labels, {'full_attention': None}) == 0
    assert query_start(labels, torch.ones(1, 1, 4, 4, dtype=torch.bool)) == 0


@pytest.mark.parametrize('case', ['batch', 'invalid_cut', 'mask', 'cache', 'eval', 'missing_local_mask'])
def test_unsupported_cases_fall_back_to_full_native_call(case):
    model = Fixture()
    decoder = model.model.language_model.layers[24]
    batch = 2 if case == 'batch' else 1
    x = torch.randn(batch, 9, 4, dtype=torch.float64)
    ple = torch.randn(batch, 9, 2, dtype=torch.float64)
    kwargs = arguments(model, x, ple, 3)
    if case == 'mask':
        kwargs['attention_mask'] = torch.ones(batch, 1, 1, 9, dtype=torch.bool)
    if case == 'missing_local_mask':
        kwargs['attention_mask'] = None
    if case == 'cache':
        kwargs['past_key_values'] = object()
    if case == 'eval':
        model.eval()
    expected = decoder(x, ple, **kwargs)
    with binding(model, enabled=True) as report:
        actual = decoder(x, ple, e4b_tail_query_start=9 if case == 'invalid_cut' else 4, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert report['layers']['model.language_model.layers.24']['forward_pruned_rows'] == 0
