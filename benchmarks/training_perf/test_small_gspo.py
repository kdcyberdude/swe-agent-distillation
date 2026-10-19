"""CPU-only GSPO formula, grouping and reward regression gates."""
import importlib.util
import ast
import math
from pathlib import Path

import pytest


def module(name):
    spec = importlib.util.spec_from_file_location('small_gspo_' + name,
        Path(__file__).parent / 'small_gspo' / (name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_generation_observer_preserves_values_rng_and_restores_hooks(tmp_path):
    from types import SimpleNamespace
    import torch

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 2.

    class Model(torch.nn.Module):
        def forward(self, input_ids):
            return input_ids + torch.rand_like(input_ids)

    native = Model()
    fake = SimpleNamespace(cuda=SimpleNamespace(Event=Event, synchronize=lambda: None))
    result = {}
    observer = module('generation_profile').Observer(fake, native, tmp_path, result)
    inputs = [torch.ones(2, 19), torch.ones(2, 1), torch.ones(2, 1)]
    torch.manual_seed(14)
    expected = [native(input_ids=x) for x in inputs]
    expected_rng = torch.get_rng_state()
    torch.manual_seed(14)
    with observer.capture(1, 0):
        actual = [native(input_ids=x) for x in inputs]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    row, = result['generation_profiles']
    assert row['closed'] and [x['phase'] for x in row['calls']] == ['prefill', 'decode', 'decode']
    assert [x['cuda_seconds'] for x in row['calls']] == [.002] * 3
    assert [x['query_tokens'] for x in row['calls']] == [19, 1, 1]
    assert not native._forward_hooks and not native._forward_pre_hooks
    with observer.capture(2, 0):
        native(input_ids=inputs[0])
    assert len(result['generation_profiles']) == 1
    with pytest.raises(RuntimeError, match='retained failure'):
        with observer.capture(1, 2):
            native(input_ids=inputs[0])
            raise RuntimeError('retained failure')
    assert not result['generation_profiles'][-1]['closed']
    assert len(result['generation_profiles'][-1]['calls']) == 1
    assert not native._forward_hooks and not native._forward_pre_hooks
    assert not torch.cuda.is_initialized()


def test_generation_profile_cannot_prepare_sustained_or_one_cycle():
    spec = importlib.util.spec_from_file_location('small_gspo_prepare',
        Path(__file__).parent / 'small_gspo_run.py')
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    with pytest.raises(ValueError, match='diagnostic'):
        prepare.prepare('unused-profile', mode='sustained', profile_generation=True)
    with pytest.raises(ValueError, match='second cycle'):
        prepare.prepare('unused-profile', pilot_steps=1, profile_generation=True)
    with pytest.raises(ValueError, match='separate bounded pilot'):
        prepare.prepare('unused-graph', mode='sustained', decode_graph=True)
    with pytest.raises(ValueError, match='separate bounded pilot'):
        prepare.prepare('unused-graph', decode_graph=True, profile_generation=True)
    with pytest.raises(ValueError, match='bounded actor pilot'):
        prepare.prepare('unused-grouped', mode='sustained', grouped_decode=True)
    with pytest.raises(ValueError, match='bounded learner pilot'):
        prepare.prepare('unused-score', mode='sustained', candidate='score')


@pytest.mark.parametrize('runtime', ['host', 'training'])
def test_native_decode_cache_restore_and_replay_bookkeeping(runtime, monkeypatch):
    import torch
    from transformers import PretrainedConfig, StaticCache, DynamicCache
    if runtime == 'training':
        path = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/transformers/cache_utils.py')
        if not path.exists():
            pytest.skip('Pinned local training runtime is unavailable')
        spec = importlib.util.spec_from_file_location('transformers._small_gspo_cache_regression', path)
        pinned = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pinned)
        StaticCache, DynamicCache = pinned.StaticCache, pinned.DynamicCache
    graph = module('decode_graph')
    config = PretrainedConfig(num_hidden_layers=35, num_kv_shared_layers=20,
        layer_types=(['sliding_attention'] * 4 + ['full_attention']) * 7)
    config.sliding_window = 512
    cache = StaticCache(config=config, max_cache_len=1030)
    generator = torch.Generator().manual_seed(80)
    prompt = torch.randn(1, 1, 1024, 4, generator=generator)
    for index in range(15):
        cache.update(prompt, prompt * 2, index)
    original = graph.snapshot(cache)
    next_token = torch.randn(1, 1, 1, 4, generator=generator)
    for index in range(15):
        cache.update(next_token, next_token * 3, index)
    expected = graph.snapshot(cache)
    graph.restore(cache, original)
    assert graph.same_cache(torch, cache, original)
    for index, layer in enumerate(cache.layers):
        # Emulate replay of native device updates without executing the Python
        # increment. This is exactly the bookkeeping omitted by CUDA graphs.
        count = getattr(layer, 'cumulative_length_int', None)
        cache.update(next_token, next_token * 3, index)
        if count is not None:
            layer.cumulative_length_int = count
    graph.advance_host_lengths(cache)
    assert graph.same_cache(torch, cache, expected)
    assert [layer.get_seq_length() for layer in cache.layers] == [1025] * 15
    # Native full-window decode constructs twelve CPU-list index tensors.
    # Precreating those indices must preserve every cache byte and counter.
    before = graph.snapshot(cache)
    for index in range(15):
        cache.update(next_token, next_token * 5, index)
    expected = graph.snapshot(cache)
    graph.restore(cache, before)
    state, remove = graph.sliding_decode_updates(torch, cache)
    original_tensor = torch.tensor
    allocations = []
    def counted_tensor(*args, **kwargs):
        allocations.append(args)
        return original_tensor(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch, 'tensor', counted_tensor)
        for index in range(15):
            cache.update(next_token, next_token * 5, index)
    assert not allocations
    assert graph.same_cache(torch, cache, expected)
    graph.restore(cache, before)
    state['enabled'] = False
    for index in range(15):
        cache.update(next_token, next_token * 5, index)
    assert graph.same_cache(torch, cache, expected)
    remove()
    assert state['restored'] and all('update' not in layer.__dict__ for layer in cache.layers)
    with pytest.raises(ValueError, match='static KV cache'):
        graph.cache_layers(DynamicCache(config=config))
    cache.layers[0].cumulative_length_int = 511
    with pytest.raises(ValueError, match='full native sliding window'):
        graph.cache_layers(cache)
    assert not torch.cuda.is_initialized()


def test_decode_graph_binding_leaves_prefill_native_and_restores_on_failure():
    from types import SimpleNamespace
    import torch

    class Gemma4TextModel(torch.nn.Module):
        def forward(self, inputs_embeds):
            return inputs_embeds + 1

    model = Gemma4TextModel().eval()
    proxy = SimpleNamespace(bfloat16=torch.bfloat16, is_grad_enabled=torch.is_grad_enabled,
                            cuda=SimpleNamespace(synchronize=lambda: None))
    inputs = torch.ones(1, 3, 1536, dtype=torch.bfloat16)
    result = {}
    with torch.no_grad():
        with module('decode_graph').binding(proxy, model, result):
            assert torch.equal(model(inputs_embeds=inputs), inputs + 1)
    assert result['decode_graph_calls'][0]['prefills'] == 1
    assert result['decode_graph_calls'][0]['restored']
    assert 'forward' not in model.__dict__
    with pytest.raises(ValueError, match='Inference-only'):
        with module('decode_graph').binding(proxy, model, result):
            model(inputs_embeds=inputs)
    assert 'forward' not in model.__dict__
    assert not torch.cuda.is_initialized()


def test_decode_graph_warmup_uses_ordered_side_stream_without_extra_decodes():
    from contextlib import contextmanager
    from types import SimpleNamespace
    import torch

    waits, calls, records = [], [], []

    class Stream:
        def wait_stream(self, other):
            waits.append((self, other))

    default, side = Stream(), Stream()
    active = [default]

    @contextmanager
    def context(stream):
        previous = active[0]
        active[0] = stream
        try:
            yield
        finally:
            active[0] = previous

    class Gemma4TextModel(torch.nn.Module):
        def forward(self, inputs_embeds):
            calls.append(active[0])
            return SimpleNamespace(last_hidden_state=SimpleNamespace(
                record_stream=lambda stream: records.append(stream)))

    model = Gemma4TextModel().eval()
    proxy = SimpleNamespace(bfloat16=torch.bfloat16, is_grad_enabled=torch.is_grad_enabled,
        cuda=SimpleNamespace(Stream=lambda: side, current_stream=lambda: active[0],
            stream=context, synchronize=lambda: None))
    with torch.no_grad(), module('decode_graph').binding(proxy, model, {}) as state:
        for _ in range(3):
            model(inputs_embeds=torch.ones(1, 1, 1536, dtype=torch.bfloat16))
    assert calls == [side] * 3
    assert records == [default] * 3
    assert waits == [(side, default), (default, side)] * 3
    assert state['warmup_decodes'] == 3 and state['restored']
    assert 'forward' not in model.__dict__
    assert not torch.cuda.is_initialized()


def test_phase_budget_includes_waits_and_excludes_unfinished_next_cycle():
    spec = importlib.util.spec_from_file_location('small_gspo_phase_readout',
        Path(__file__).parent / 'small_gspo_profile_readout.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    ranks = [dict(rank=i, steps=[dict(start=0., end=10., event_cursor=0, useful_update=True)],
        events=[dict(phase='generation', start=0., end=2., useful_flops_estimate=1e12),
                dict(phase='learner', start=4., end=8., useful_flops_estimate=3e12),
                dict(phase='generation', start=10., end=12., useful_flops_estimate=1e12)])
             for i in range(6)]
    report = reader.summarize(ranks, 6)
    cycle, = report['cycles']
    assert cycle['useful_flops_estimate'] == 24e12
    assert cycle['approximate_mfu_percent'] == 40.
    assert cycle['maximum_seconds_for_mfu50'] == 8.
    assert cycle['required_speedup_for_mfu50'] == 1.25
    assert report['sustained_qualified'] is report['training_quality_qualified'] is False
    with pytest.raises(ValueError, match='Six distinct'):
        reader.summarize([ranks[0]] * 6, 6)


def test_exact_state_comparison_detects_changed_adapter_moment_rng_and_density():
    import copy
    import torch
    spec = importlib.util.spec_from_file_location('small_gspo_compare',
        Path(__file__).parent / 'small_gspo_compare.py')
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    original = dict(adapter=torch.ones(3, dtype=torch.bfloat16),
        optimizer=[dict(moment=torch.zeros(2), step=3)],
        behavior=[dict(tokens=torch.tensor([8, 1]), logps=torch.tensor([-.5, -1.]))],
        rng=torch.tensor([1, 4], dtype=torch.uint8))
    assert comparison.differences(torch, original, copy.deepcopy(original)) == []
    changed = copy.deepcopy(original)
    changed['adapter'][0] = 2
    changed['optimizer'][0]['moment'][1] = 1
    changed['behavior'][0]['logps'][0] -= .001
    changed['rng'][0] += 1
    assert comparison.differences(torch, original, changed) == [
        'root.adapter', 'root.optimizer[0].moment', 'root.behavior[0].logps', 'root.rng']


def test_mfu50_requires_strict_bound_complete_hardware_and_all_six_updates():
    import copy
    spec = importlib.util.spec_from_file_location('small_gspo_readout',
        Path(__file__).parent / 'small_gspo_readout.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    report = dict(diagnostic=False, mfu600_lower_percent=50.01,
        same_window_hardware=dict(complete_cycle_900_qualified=True),
        sustained600=[dict(minute=i, mfu_lower_percent=50.01) for i in range(1, 11)],
        roi600_useful_updates_per_rank=[4] * 6,
        nonzero_attention_vjp_qualified_ranks=list(range(6)),
        behavior_density_qualified=True, attention_numerical_gates_complete=True)
    assert reader.sustained_mfu_qualified(report, 50)
    for key, value in [('mfu600_lower_percent', 50.), ('diagnostic', True),
                       ('same_window_hardware', {}), ('sustained600', report['sustained600'][:-1]),
                       ('roi600_useful_updates_per_rank', [4, 4, 4, 4, 4, 0]),
                       ('nonzero_attention_vjp_qualified_ranks', [0, 1, 2, 3, 4, 4]),
                       ('behavior_density_qualified', False), ('attention_numerical_gates_complete', False)]:
        invalid = copy.deepcopy(report)
        invalid[key] = value
        assert not reader.sustained_mfu_qualified(invalid, 50), key
    assert reader.sustained_mfu_qualified(dict(report, mfu600_lower_percent=50.), 10)
    for lower in (50., 49.99):
        invalid = copy.deepcopy(report)
        invalid['mfu600_lower_percent'] = 60.
        invalid['sustained600'][4]['mfu_lower_percent'] = lower
        assert not reader.sustained_mfu_qualified(invalid, 50)


def test_sequence_clip_is_shared_across_tokens_and_backward_matches_fp64():
    import torch
    objective = module('contract').sequence_loss
    logps = torch.tensor([[.001, -.001, float('nan')], [.0002, .0002, .0002]],
                         dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(logps)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    advantage = torch.tensor([1., -2.], dtype=torch.float64)
    loss = objective(torch, logps, old, advantage, mask)
    loss.backward()
    assert float(loss.detach()) == pytest.approx((-1+2*math.exp(.0002))/2)
    assert logps.grad[0].tolist() == [-.25, -.25, 0.]
    assert logps.grad[1].tolist() == pytest.approx([math.exp(.0002)/3]*3)
    # Equal response weighting, independent of the unequal response lengths.
    assert float(logps.grad[0].sum()) == -.5
    clipped = torch.full((1, 3), .001, dtype=torch.float64, requires_grad=True)
    objective(torch, clipped, torch.zeros_like(clipped), torch.ones(1), torch.ones_like(clipped)).backward()
    assert torch.equal(clipped.grad, torch.zeros_like(clipped))
    assert not torch.cuda.is_initialized()


def test_zero_variance_advantages_are_retained_and_empty_responses_rejected():
    import torch
    objective = module('contract').sequence_loss
    values = torch.randn(8, 5, requires_grad=True)
    loss = objective(torch, values, values.detach(), torch.zeros(8), torch.ones_like(values))
    loss.backward()
    assert loss == 0 and torch.equal(values.grad, torch.zeros_like(values))
    with pytest.raises(ValueError, match='valid token'):
        objective(torch, values, values.detach(), torch.zeros(8), torch.zeros_like(values))


def test_original_correctness_format_and_calibration_rewards():
    data = module('dataset')
    correct = 'Probabilities: A=100%, B=0%, C=0%, D=0%\nAnswer: A'
    wrong = 'Probabilities: A=0%, B=100%, C=0%, D=0%\nAnswer: B'
    texts = [correct, wrong, 'missing']
    assert data.mcqa_correctness(texts, ['A']*3) == [1., 0., 0.]
    assert data.mcqa_format(texts) == [.1, .1, 0.]
    assert data.mcqa_calibration(texts, ['A']*3) == [.25, 0., 0.]
    assert data.probability_vector('Probabilities: A=nan%, B=0%, C=0%, D=0%') is None
    assert data.probability_vector('Probabilities: A=20%, B=20%, C=20%, D=20%') is None


def test_token_level_loss_cannot_pass_sequence_config_gate():
    with pytest.raises(ValueError, match='importance_sampling_level'):
        module('contract').validate_config({'importance_sampling_level': 'token'})


def test_interval_lower_bound_excludes_unfinished_or_boundary_crossing_work():
    spec = importlib.util.spec_from_file_location('small_gspo_readout',
        Path(__file__).parent / 'small_gspo_readout.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    events = [dict(start=a, end=b, useful_flops_estimate=f)
              for a, b, f in [(0, 2, 10), (2, 4, 20), (4, 8, 30), (8, 9, 40)]]
    assert reader.work_bounds(events, 1, 8) == (50, 60)


def test_original_installed_unsloth_sequence_formula_and_gradients():
    import torch
    source = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/unsloth_zoo/rl_replacements.py')
    if not source.exists():
        pytest.skip('Pinned local training runtime is unavailable')
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'grpo_compute_loss')
    function.decorator_list = []
    scope = dict(torch=torch, math=math)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
    for on_policy in (False, True):
        new = torch.tensor([[.0001, -.0001, 100.], [.0002, -.0001, .0003]],
                           dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        old = new.detach() if on_policy else torch.zeros_like(new)
        advantages = torch.tensor([1., -2.], dtype=torch.float64)
        reference = module('contract').sequence_loss(torch, new, old, advantages, mask)/8
        original = scope['grpo_compute_loss'](None, new, None if on_policy else old,
            None, torch.zeros_like(mask), mask, 0., advantages,
            loss_type='grpo', importance_sampling_level='sequence', epsilon_low=.0003,
            epsilon_high=.0004, current_gradient_accumulation_steps=8)[0]
        assert torch.equal(original, reference)
        assert torch.equal(torch.autograd.grad(original, new, retain_graph=True)[0],
                           torch.autograd.grad(reference, new)[0])


def test_optimized_route_accepts_only_unpadded_prompt_right_padded_completion():
    import torch
    validate = module('optimized_attention').validate_batch
    good = dict(prompt_mask=torch.ones(1, 5), completion_mask=torch.tensor([[1, 1, 0]]))
    validate(torch, good)
    for prompt, completion in [(torch.tensor([[0, 1]]), torch.ones(1, 2)),
                               (torch.ones(1, 2), torch.tensor([[1, 0, 1]])),
                               (torch.ones(1, 2), torch.zeros(1, 2))]:
        with pytest.raises(ValueError):
            validate(torch, dict(prompt_mask=prompt, completion_mask=completion))


@pytest.mark.parametrize('local', [False, True])
def test_zero_incoming_gate_retries_and_preserves_each_attempt(monkeypatch, tmp_path, local):
    import sys
    from types import SimpleNamespace
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    optimized = module('optimized_attention')
    operation = lambda q, k, v: q.transpose(1, 2)*2
    monkeypatch.setitem(sys.modules, 'small_sft_bmm_attention',
                        SimpleNamespace(create=lambda *a, **kw: operation))
    monkeypatch.setitem(sys.modules, 'small_sft_flash_attention',
                        SimpleNamespace(create=lambda *a, **kw: operation))
    attempts = []
    def qualify(torch, q, k, v, incoming, local, operations, output, label):
        attempts.append(label)
        return dict(passed=True, incoming_nonzero=bool(incoming.abs().sum()))
    monkeypatch.setattr(optimized, 'qualify', qualify)
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    state, restore = optimized.install(torch, {}, tmp_path, retain_full=True)
    try:
        state['learner'] = True
        q = torch.ones(1, 8, 4, 256 if local else 512, dtype=torch.bfloat16, requires_grad=True)
        k = v = q[:, :1].detach()
        label = 'local' if local else 'global'
        for multiplier in (0, 1, 1):
            out, _ = ALL_ATTENTION_FUNCTIONS['sdpa'](
                SimpleNamespace(is_sliding=local), q, k, v, None, scaling=1.)
            (out.sum()*multiplier).backward()
            assert state['gates'][label]['incoming_nonzero'] == bool(multiplier)
        assert attempts == [label+'-attempt0', label+'-attempt1']
        assert [r['incoming_nonzero'] for r in state['gate_attempts']] == [False, True]
        if not local:
            saved = torch.load(tmp_path / 'actual-global-attention.pt', weights_only=True)
            assert saved['actual_nonzero_learner_gradient']
            assert torch.equal(saved['query'], q.detach())
            assert bool(saved['incoming'].abs().sum())
        else:
            assert not (tmp_path / 'actual-global-attention.pt').exists()
    finally:
        restore()
    assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original
    assert not torch.cuda.is_initialized()


def test_balanced_assignment_preserves_all_original_groups_and_weights():
    order = module('contract').group_assignment(True)
    assert sorted(order) == list(range(6))
    assert [order[i] % 2 for i in (0, 1, 5)] == [1, 1, 1]
    assert [order[i] % 2 for i in (2, 3, 4)] == [0, 0, 0]
    rewards = [[i/8 for i in range(8)] for _ in order]
    assert sum(sum(rewards[i])/8 for i in order)/6 == sum(sum(g) for g in rewards)/48


def test_more_vram_batches_only5090s_without_dropping_or_duplicating_responses():
    contract = module('contract')
    for rank in range(6):
        slices = contract.generation_slices(rank, True)
        assert [i for part in slices for i in range(part.start, part.stop)] == list(range(8))
        assert max(part.stop-part.start for part in slices) == (2 if rank in (0, 1, 5) else 1)
        assert len(contract.generation_slices(rank)) == 8


def test_original_head_backward_precision_scope_restores_body_and_aborted_graph():
    import torch
    initial = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    record = {}
    wrapped, restore = module('head_precision').wrap(torch, lambda x: x*2, record)
    x = torch.tensor([1., 2.], requires_grad=True)
    output = wrapped(x)
    seen = []
    output.register_hook(lambda g: seen.append(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
    output.sum().backward()
    assert seen == [False]
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == initial
    assert torch.equal(x.grad, torch.tensor([2., 2.]))
    assert record['head_backward_precision']['backward_calls'] == 1
    wrapped(torch.tensor([1.], requires_grad=True))
    restore()
    assert record['head_backward_precision']['restored']
    assert not record['head_backward_precision']['active']
    assert not torch.cuda.is_initialized()


def test_worker_constructor_against_installed_grpo_dataclass_on_cpu(tmp_path):
    import dataclasses
    import torch
    from transformers import TrainingArguments
    class CPUArguments(TrainingArguments):
        def __post_init__(self):
            # Device/Accelerate initialization is independent of TRL's real
            # generation-batch checks and unavailable in the CPU host runtime.
            pass
    source = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/trl/trainer/grpo_config.py')
    if not source.exists():
        pytest.skip('Pinned local training runtime is unavailable')
    definition = next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == 'GRPOConfig')
    scope = dict(TrainingArguments=CPUArguments, dataclass=dataclasses.dataclass,
                 field=dataclasses.field)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), 'exec'), scope)
    class SixCPUProcesses(scope['GRPOConfig']):
        @property
        def world_size(self):
            return 6
    def construct(**kwargs):
        return SixCPUProcesses(use_cpu=True, bf16=False, fp16=False, **kwargs)
    worker = Path(__file__).parent / 'small_gspo/worker.py'
    call = next(n for n in ast.walk(ast.parse(worker.read_text()))
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'GRPOConfig')
    config = eval(compile(ast.Expression(call), str(worker), 'eval'), dict(GRPOConfig=construct, output=tmp_path))
    assert config.generation_batch_size == 48
    assert config.steps_per_generation == config.num_generations == config.gradient_accumulation_steps == 8
    with pytest.raises(ValueError, match='both configured'):
        construct(output_dir=str(tmp_path), num_generations=8, steps_per_generation=8, generation_batch_size=48)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('window', [None, 512])
def test_future_padding_cannot_change_valid_causal_outputs_or_gradients(window):
    import torch
    # More than512 PAD rows exercises fully masked native local query rows.
    length, valid = (23, 17) if window is None else (577, 33)
    generator = torch.Generator().manual_seed(114)
    q, k, v = [torch.randn(1, h, length, 4, generator=generator, dtype=torch.float64,
                           requires_grad=True) for h in (8, 1, 1)]
    positions = torch.arange(length)
    causal = positions[:, None] >= positions[None, :]
    if window:
        causal &= (positions[:, None]-positions[None, :]) < window
    padded = causal & (positions[None, :] < valid)
    def attention(mask):
        return torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(8, 1),
            v.repeat_interleave(8, 1), attn_mask=mask, scale=1.)
    original, candidate = attention(padded), attention(causal)
    incoming = torch.randn(original.shape, generator=generator, dtype=torch.float64)
    incoming[:, :, valid:] = 0
    first = torch.autograd.grad(original, (q, k, v), incoming, retain_graph=True)
    second = torch.autograd.grad(candidate, (q, k, v), incoming)
    assert torch.equal(original[:, :, :valid], candidate[:, :, :valid])
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert torch.equal(b[:, :, valid:], torch.zeros_like(b[:, :, valid:]))
    assert not torch.cuda.is_initialized()


def test_behavior_probabilities_follow_exact_actions_and_shuffled_duplicate_rows():
    import torch
    sampling = module('behavior')
    scores = [torch.tensor([[1., 2., 3.], [3., 1., 2.]]),
              torch.tensor([[2., 1., 3.], [1., 3., 2.]])]
    sequences = torch.tensor([[9, 2, 0], [9, 1, 2]])
    recorder = sampling.Recorder(torch, 1)
    before_rng = torch.get_rng_state()
    for index, score in enumerate(scores):
        assert recorder(sequences[:, :index+1], score) is score
    actual = recorder.finish(sequences)
    assert torch.equal(before_rng, torch.get_rng_state())
    expected = torch.stack([s.double().softmax(-1)[torch.arange(2), sequences[:, i+1]].log()
                            for i, s in enumerate(scores)], dim=1)
    torch.testing.assert_close(actual.double(), expected, atol=2e-7, rtol=2e-7)
    group = sampling.Group()
    for row in (0, 1, 0):
        group.add(sequences[row, :1], sequences[row, 1:], actual[row])
    for row in (1, 0, 0):
        assert torch.equal(group.take(torch, sequences[row, :1],
            sequences[row, 1:], 2), actual[row])
    assert not group.rows
    with pytest.raises(ValueError, match='unconsumed'):
        group.take(torch, sequences[0, :1], sequences[0, 1:], 2)
    assert not torch.cuda.is_initialized()


def test_native_hf_sampling_recorder_preserves_actions_rng_and_reported_scores():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessorList
    sampling = module('behavior')
    torch.manual_seed(78)
    config = GPT2Config(vocab_size=17, n_embd=16, n_layer=1, n_head=2, n_positions=32,
                       bos_token_id=2, eos_token_id=1, pad_token_id=0)
    config._attn_implementation = 'eager'
    model = GPT2LMHeadModel(config).eval()
    ids = torch.tensor([[2, 5, 7], [2, 4, 8]])
    settings = dict(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
        temperature=1., top_p=1., top_k=0, max_new_tokens=5, min_new_tokens=2,
        forced_eos_token_id=1, use_cache=True)
    torch.manual_seed(115)
    original = model.generate(**settings, return_dict_in_generate=True, output_scores=True)
    original_rng = torch.get_rng_state()
    torch.manual_seed(115)
    recorder = sampling.Recorder(torch, ids.shape[1])
    recorded = model.generate(**settings, logits_processor=LogitsProcessorList([recorder]))
    assert torch.equal(recorded, original.sequences)
    assert torch.equal(torch.get_rng_state(), original_rng)
    actual = recorder.finish(recorded)
    reference = torch.stack([score.log_softmax(-1).gather(1,
        original.sequences[:, ids.shape[1]+index:ids.shape[1]+index+1]).squeeze(1)
        for index, score in enumerate(original.scores)], dim=1)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    group = sampling.Group()
    for row in range(len(ids)):
        actions = recorded[row, ids.shape[1]:]
        terminal = (actions == config.eos_token_id).nonzero().flatten()
        count = int(terminal[0])+1 if len(terminal) else len(actions)
        group.add(ids[row], actions[:count], actual[row, :count])
        retained = group.take(torch, ids[row], actions, count)
        assert bool(torch.isfinite(retained).all())
    if recorded.shape[1] == ids.shape[1]+settings['max_new_tokens']:
        ended_at_limit = recorded[:, -1] == config.eos_token_id
        assert torch.equal(actual[ended_at_limit, -1], torch.zeros(int(ended_at_limit.sum())))
    assert recorder.previous is None and recorder.normalizer is None
    assert not torch.cuda.is_initialized()
