"""CPU contracts for the actual official notebook and independent evaluation."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import sys

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('convergence_protocol', HERE / 'grpo_convergence/protocol.py')
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)
UPSTREAM = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/upstream/Gemma4_(E2B)_Reinforcement_Learning_Sudoku_Game.ipynb')


def test_evaluation_does_not_change_training_rng_even_on_failure():
    np.random.seed(3407)
    state = np.random.get_state()
    with pytest.raises(RuntimeError), protocol.numpy_seed(np, 20000):
        np.random.random(100)
        raise RuntimeError()
    restored = np.random.get_state()
    assert state[0] == restored[0] and np.array_equal(state[1], restored[1]) and state[2:] == restored[2:]


@pytest.mark.skipif(not UPSTREAM.exists(), reason='Downloaded upstream fixture remains local')
def test_notebook_keeps_asymmetric_bnpo_clipping_and_default_schedule():
    value = protocol.config(UPSTREAM, 3700, 60, '/output')
    assert (value['loss_type'], value['epsilon'], value['epsilon_high'], value['delta']) == ('bnpo', .2, .28, 1.5)
    assert value['mask_truncated_completions'] is True
    assert (value['warmup_ratio'], value['lr_scheduler_type'], value['optim']) == (.1, 'linear', 'adamw_8bit')
    assert (value['per_device_train_batch_size'], value['gradient_accumulation_steps'], value['num_generations']) == (1, 2, 2)


@pytest.mark.skipif(not UPSTREAM.exists(), reason='Downloaded upstream fixture remains local')
def test_pinned_notebook_game_and_all_reward_values():
    helpers = dict(execute_with_time_limit=lambda _: lambda function: function,
        check_python_modules=lambda text: (True, {}), create_locked_down_function=lambda text: None)
    scope = protocol.namespace(UPSTREAM, helpers)
    bad = [[{'content': 'No function'}]]
    assert scope['function_works'](bad) == [-2.]
    assert scope['no_cheating'](bad) == [-1.]
    assert scope['strategy_succeeds'](bad) == [0.]
    a = scope['SudokuGame'](difficulty=40, seed=20000)
    b = scope['SudokuGame'](difficulty=40, seed=20000)
    assert a.board() == b.board()
    assert sum(cell == 0 for row in a.board() for cell in row) == 40
    assert len(protocol.heldout(scope, ['No function'])) == 1
    assert protocol.heldout(scope, ['No function'])[0]['success_rate'] == 0


def test_modified_upstream_cannot_be_used(tmp_path):
    path = tmp_path / 'modified.ipynb'
    path.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        protocol.notebook(path)


def candidate(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_candidate', HERE / 'grpo_convergence/candidate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bnpo_token_normalization_is_independent_of_microbatch_split(monkeypatch):
    import torch
    module = candidate(monkeypatch)
    current = torch.zeros((2, 4), dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]])
    advantages = torch.tensor([1., -1.])
    together = module.bnpo(torch, current, None, advantages, mask, 5)
    together.backward()
    expected = torch.tensor([[-.2, 0, 0, 0], [.2, .2, .2, .2]], dtype=torch.float64)
    assert torch.equal(current.grad, expected)
    separate = torch.zeros_like(current, requires_grad=True)
    for row in range(2):
        module.bnpo(torch, separate[row:row+1], None, advantages[row:row+1], mask[row:row+1], 5).backward()
    assert torch.equal(separate.grad, expected)


def test_asymmetric_clip_delta_and_fully_truncated_group(monkeypatch):
    import torch
    module = candidate(monkeypatch)
    ratio = torch.tensor([[.5, .9, 1.1, 1.35, 1.7]], dtype=torch.float64)
    current = ratio.log().requires_grad_()
    mask = torch.ones_like(current)
    positive = module.bnpo(torch, current, torch.zeros_like(current), torch.tensor([1.]), mask, 5)
    assert float(positive.detach()) == pytest.approx(-(.5+.9+1.1+1.28+1.28)/5)
    positive.backward()
    assert torch.allclose(current.grad, torch.tensor([[-.1, -.18, -.22, 0., 0.]], dtype=torch.float64))
    negative = module.bnpo(torch, current, torch.zeros_like(current), torch.tensor([-1.]), mask, 5)
    assert float(negative.detach()) == pytest.approx((.8+.9+1.1+1.35+1.5)/5)
    zero = module.bnpo(torch, current, None, torch.tensor([1.]), torch.zeros_like(mask), 0)
    assert torch.isfinite(zero) and float(zero.detach()) == 0


def test_bnpo_matches_installed_unsloth_forward_and_gradients(monkeypatch):
    import ast
    import math
    import torch
    path = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/unsloth_zoo/rl_replacements.py')
    if not path.exists():
        pytest.skip('Pinned copied Unsloth runtime remains local')
    node = next(node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'grpo_compute_loss')
    node.decorator_list = []
    scope = dict(torch=torch, math=math)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    native = scope['grpo_compute_loss']
    module = candidate(monkeypatch)
    for count in (None, 7, 0):
        x = torch.tensor([[.5, .9, 1.1, 1.35, 1.7], [.5, .9, 1.1, 1.35, 1.7]], dtype=torch.float64).log()
        # Extreme old/new disagreement on masked tokens must never create NaN.
        x[:, -1] = 1000
        mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0]]) if count != 0 else torch.zeros((2, 5))
        advantage = torch.tensor([1., -1.], dtype=torch.float64)
        a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
        control = native(None, a, torch.zeros_like(a), None, torch.zeros_like(a), mask, 0., advantage,
            loss_type='bnpo', epsilon_low=.2, epsilon_high=.28, delta=1.5,
            num_items_in_batch=count, current_gradient_accumulation_steps=2, steps_per_generation=2)[0]
        proposed = module.bnpo(torch, b, torch.zeros_like(b), advantage, mask, count)
        control.backward(); proposed.backward()
        assert torch.equal(control, proposed)
        assert torch.equal(a.grad, b.grad)
        assert torch.isfinite(b.grad).all()
        # The installed Unsloth defaults add clipped k3 KL with beta.001.
        for beta in (.001,):
            a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
            ref = torch.tensor([[-.25, .25, .5, 25., -1000.]]*2, dtype=torch.float64)
            control = native(ref, a, torch.zeros_like(a), None, torch.zeros_like(a), mask, beta, advantage,
                loss_type='bnpo', epsilon_low=.2, epsilon_high=.28, delta=1.5,
                num_items_in_batch=count, current_gradient_accumulation_steps=2, steps_per_generation=2)[0]
            proposed = module.bnpo(torch, b, torch.zeros_like(b), advantage, mask, count, ref=ref, beta=beta)
            control.backward(); proposed.backward()
            assert torch.equal(control, proposed)
            assert torch.equal(a.grad, b.grad)
            assert torch.isfinite(b.grad).all()


def test_attention_reference_vjp_against_independent_fp64_autograd(monkeypatch):
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_oracle', HERE / 'grpo_convergence/oracle.py')
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    generator = torch.Generator().manual_seed(11)
    tensors = [torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
        for shape in ((1, 4, 19, 7), (1, 1, 19, 7), (1, 1, 19, 7))]
    incoming = torch.randn((1, 19, 4, 7), generator=generator, dtype=torch.float64)
    for window in (5, 19):
        q, k, v = tensors
        ids = torch.arange(19)
        mask = (ids[:, None] >= ids[None, :]) & (ids[:, None]-ids[None, :] < window)
        output = ((q @ k.transpose(-1, -2)).masked_fill(~mask, -float('inf')).softmax(-1) @ v).transpose(1, 2)
        gradients = torch.autograd.grad(output, tensors, incoming)
        with torch.no_grad():
            expected = oracle.reference(torch, q, k, v, incoming, window, dtype=torch.float64)
        for name, actual in zip(('Y', 'dQ', 'dK', 'dV'), (output, *gradients)):
            assert torch.allclose(actual, expected[name], rtol=1e-12, atol=1e-12)


def test_reference_scoring_never_leaks_attention_checkpoint_cache(monkeypatch):
    import torch
    from test_small_sft_attention_cache23 import cpu_attention, model_classes
    from small_sft_attention_cache23 import binding
    module = candidate(monkeypatch)
    generator = cpu_attention.__wrapped__()
    _, current = next(generator)
    try:
        Text, gemma = model_classes(current)
        model = Text()
        with binding(torch, gemma, enabled=True, local_layer_count=0) as metadata:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            saved = [(model.layers[index], model.layers[index]._gradient_checkpointing_func)
                for index in metadata['selected_layer_indices']]
            for layer, cached in saved:
                layer._gradient_checkpointing_func = module.guard_reference_checkpoint(torch, cached)
            try:
                hidden = torch.randn(1, 4, 8, 256, requires_grad=True)
                with torch.no_grad():
                    reference = model(hidden, {}).clone()
                assert metadata['cached_output_bytes'] == metadata['cached_forward_calls'] == 0
                actual = model(hidden, {})
                actual.sum().backward()
                assert torch.equal(actual.detach(), reference)
                assert torch.isfinite(hidden.grad).all()
                assert metadata['cached_output_bytes'] == 0
                assert metadata['cached_forward_calls'] == metadata['reused_forward_calls'] == 2
            finally:
                for layer, cached in saved:
                    layer._gradient_checkpointing_func = cached
    finally:
        generator.close()


def test_zero_solver_rates_cannot_hide_worse_partial_reward(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_compare', HERE / 'grpo_convergence/compare.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def evaluation(reward, samples=128):
        return dict(passed=True, closed=True, model_sha256={'weights': 'same'}, initial_adapter_sha256='same',
            prompt_token_ids=[1, 2], generation_configuration={'temperature': 1.}, training_updates=0, evaluation_batch_groups=4,
            evaluation_samples=[dict(seed=100000+i//2,
            sample=i%2, heldout=dict(success_rate=0.), heldout_reward=reward) for i in range(samples)])
    result = module.compare(evaluation(10.), evaluation(1.))
    assert not result['fields']['heldout_success_rate']['passed']
    assert result['fields']['heldout_success_rate']['confidence_95'][0] < 0
    assert not result['fields']['heldout_reward']['passed']
    assert not result['pilot_noninferior']
    insufficient = module.compare(evaluation(10., 192), evaluation(10., 192))
    assert not insufficient['fields']['heldout_reward']['passed']
    larger = module.compare(evaluation(10., 288), evaluation(10., 288))
    assert larger['pilot_noninferior']
    assert larger['fields']['heldout_reward']['confidence_95'][0] < 0
    assert larger['heldout_reward_range'] == [-22., 32.]
    missing = evaluation(10.)
    missing['evaluation_samples'].pop()
    with pytest.raises(ValueError, match='matched'):
        module.compare(evaluation(10.), missing)
    changed = evaluation(10.)
    changed['generation_configuration']['temperature'] = .5
    with pytest.raises(ValueError, match='contract differs'):
        module.compare(evaluation(10.), changed)
    changed = evaluation(10.)
    changed['evaluation_board_seeds'] = list(range(30000, 30064))
    with pytest.raises(ValueError, match='boards'):
        module.compare(evaluation(10.), changed)
    duplicate = evaluation(10.)
    duplicate['evaluation_samples'].append(duplicate['evaluation_samples'][0])
    with pytest.raises(ValueError, match='Duplicate'):
        module.compare(evaluation(10.), duplicate)


@pytest.mark.skipif(not UPSTREAM.exists(), reason='Downloaded upstream fixture remains local')
def test_reward_range_includes_the_notebook_import_penalty():
    helpers = dict(execute_with_time_limit=lambda _: lambda function: function,
        check_python_modules=lambda text: (False, {'error': 'Forbidden import'}),
        create_locked_down_function=lambda text: None)
    scope = protocol.namespace(UPSTREAM, helpers)
    text = '```python\ndef strategy(board, initial):\n    import os\n    return (0, 0, 1)\n```'
    completions = [[{'content': text}]]
    assert scope['function_works'](completions) == [-2.]
    assert scope['no_cheating'](completions) == [-20.]
    assert protocol.heldout(scope, [text])[0]['valid_function'] is False
    assert scope['function_works'](completions)[0]+scope['no_cheating'](completions)[0] == -22.


def test_resume_state_checks_optimizer_moments_and_scheduler(monkeypatch):
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    from resume_state import differences
    expected = {'state': {0: {'state1': torch.tensor([1, 2], dtype=torch.uint8)}},
        'param_groups': [{'lr': 5e-5, 'params': [0]}]}
    assert differences(expected, expected) == []
    changed = {'state': {0: {'state1': torch.tensor([1, 3], dtype=torch.uint8)}},
        'param_groups': [{'lr': 1e-5, 'params': [0]}]}
    assert differences(expected, changed) == ['state.state.0.state1', 'state.param_groups.0.lr']


def test_trained_default_restore_preserves_reference_and_parameters(monkeypatch, tmp_path):
    pytest.importorskip('peft')
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.tuners.lora import torchao as ao
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    from resume_state import restore_default_adapter, differences
    monkeypatch.setattr(ao, 'is_torchao_available', lambda: False)
    config = LoraConfig(r=2, lora_alpha=4, target_modules=['0'])
    model = get_peft_model(torch.nn.Sequential(torch.nn.Linear(4, 4, dtype=torch.bfloat16)), config)
    model.add_adapter('ref', config)
    model.set_adapter('default')
    clone = lambda state: {key: value.detach().clone() for key, value in state.items()}
    initial = clone(get_peft_model_state_dict(model))
    reference = clone(get_peft_model_state_dict(model, adapter_name='ref'))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if '.default.' in name:
                parameter.add_(1.)
    expected = clone(get_peft_model_state_dict(model))
    identities = {key: id(value) for key, value in model.named_parameters()}
    model.save_pretrained(tmp_path)
    set_peft_model_state_dict(model, initial)
    model.load_adapter(tmp_path / 'ref', 'ref', torch_device='cpu')
    restored_reference = clone(get_peft_model_state_dict(model, adapter_name='ref'))
    assert all(torch.equal(reference[key].float(), value.float()) for key, value in restored_reference.items())
    assert differences(expected, get_peft_model_state_dict(model))
    assert restore_default_adapter(model, tmp_path)['exact']
    assert not differences(expected, get_peft_model_state_dict(model))
    assert not differences(restored_reference, get_peft_model_state_dict(model, adapter_name='ref'))
    assert identities == {key: id(value) for key, value in model.named_parameters()}


def test_training_energy_requires_counters_bracketing_both_boundaries(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_readout', HERE / 'grpo_convergence/readout.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / 'telemetry.csv'
    path.write_text('monotonic_seconds,energy_millijoules\n0,0\n1,1000\n2,2000\n3,3000\n')
    worker = dict(training_start_monotonic=.5, training_seconds=12., prior_training_seconds=10.)
    assert module.energy(tmp_path, worker)['training_joules_bounds'] == [1., 3.]
    worker['training_seconds'] = 14.
    assert module.energy(tmp_path, worker)['training_joules_bounds'] is None


def test_grpo_checkpoint_toggles_reuse_guards_and_finish_backward(monkeypatch):
    from contextlib import ExitStack
    import torch
    from test_small_sft_attention_cache23 import cpu_attention, model_classes
    from small_sft_attention_cache23 import binding
    module = candidate(monkeypatch)
    generator = cpu_attention.__wrapped__()
    _, current = next(generator)
    try:
        Text, gemma = model_classes(current)
        model = Text()
        original_enable = model.gradient_checkpointing_enable
        with ExitStack() as stack:
            metadata = stack.enter_context(binding(torch, gemma, enabled=True, local_layer_count=0))
            enable = module.checkpoint_enabler(torch, original_enable, model, metadata, stack)
            for _ in range(3):
                enable()
                hidden = torch.randn(1, 4, 8, 256, requires_grad=True)
                with torch.no_grad():
                    reference = model(hidden, {}).clone()
                assert metadata['cached_output_bytes'] == 0
                enable()  # TRL restores checkpointing after reference scoring.
                actual = model(hidden, {})
                with pytest.raises(RuntimeError, match='unreplayed'):
                    enable()
                actual.sum().backward()
                assert torch.equal(actual.detach(), reference)
                assert torch.isfinite(hidden.grad).all()
                assert metadata['cached_output_bytes'] == 0
                assert metadata['cached_forward_calls'] == metadata['reused_forward_calls']
    finally:
        generator.close()


def test_evaluation_blocks_cannot_mix_checkpoints(monkeypatch, tmp_path):
    import json
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_blocks', HERE / 'grpo_convergence/compare.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    value = dict(passed=True, closed=True, arm='unsloth', model_sha256={'weights':'same'},
        initial_adapter_sha256='same', prompt_token_ids=[1,2], generation_configuration={},
        evaluation_checkpoint_sha256='checkpoint1', training_updates=0, evaluation_batch_groups=4)
    paths = [tmp_path/'first.json', tmp_path/'second.json']
    for index, path in enumerate(paths):
        path.write_text(json.dumps(dict(value, evaluation_samples=[{'seed':100000+index}])))
    assert len(module.load_blocks(paths)['evaluation_samples']) == 2
    paths[1].write_text(json.dumps(dict(value, evaluation_checkpoint_sha256='checkpoint2', evaluation_samples=[])))
    with pytest.raises(ValueError, match='checkpoint_sha256'):
        module.load_blocks(paths)


def test_evaluation_accepts_nullable_single_beam_defaults(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_sampling_config', HERE / 'grpo_convergence/evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(do_sample=True, num_beams=None, num_return_sequences=None,
        temperature=1., top_p=1., top_k=0, repetition_penalty=1., min_p=None)
    module.validate_sampling(config)
    config.num_beams = 2
    with pytest.raises(ValueError, match='neutral'):
        module.validate_sampling(config)
    config.num_beams = 1
    config.num_return_sequences = 2
    with pytest.raises(ValueError, match='neutral'):
        module.validate_sampling(config)


def test_behavior_likelihood_alignment_ignores_padding_and_measures_ratio(monkeypatch):
    import math
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    from likelihood_audit import alignment
    behavior = torch.tensor([[-2., -2., float('inf')]], dtype=torch.float64)
    learner = torch.tensor([[-2., -2.+math.log(2), float('nan')]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False]])
    result = alignment(torch, behavior, learner, mask)
    assert result['active_tokens'] == 2
    assert result['ratio_rms_deviation'] == pytest.approx(1/math.sqrt(2))
    assert result['mean_absolute_log_ratio'] == pytest.approx(math.log(2)/2)
    assert result['ratio_outside_original_clip_fraction'] == .5
    assert alignment(torch, behavior, behavior, mask)['probability_relative_l2'] == 0


def test_heldout_reward_keeps_import_penalty_and_complete_board_execution(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    from evaluate import score_heldout_reward
    assert score_heldout_reward(dict(valid_function=False, puzzles=[]), -2., -20.) == -22.
    solved = dict(valid_function=True, puzzles=[dict(solved=True, moves=40)]*64)
    assert score_heldout_reward(solved, 1., 1.) == 32.
    with pytest.raises(ValueError, match='Incomplete'):
        score_heldout_reward(dict(solved, puzzles=solved['puzzles'][:-1]), 1., 1.)


def test_checkpoint_selection_uses_all_training_rewards_and_earliest_tie(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    from select_checkpoint import choose
    checkpoints = [dict(step=1, elapsed_seconds=0), dict(step=10, elapsed_seconds=600),
        dict(step=20, elapsed_seconds=1200)]
    rows = [dict(step=index, total_reward=[32., 32.] if index < 10 else [-22., -22.]) for index in range(20)]
    assert choose(checkpoints, rows)['selected']['step'] == 10
    assert choose(checkpoints, rows)['candidates'][-1]['training_reward_mean'] == -22.
    for row in rows:
        row['total_reward'] = [1., 1.]
    assert choose(checkpoints, rows)['selected']['step'] == 10


def test_rescore_uses_new_boards_without_mutating_samples_or_global_cohort(monkeypatch, tmp_path):
    import json
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    import rescore_new_boards as module
    monkeypatch.setattr(module, 'scope_for', lambda plan: dict(function_works=lambda rows: [-2.],
        no_cheating=lambda rows: [-20.]))
    original = dict(passed=True, closed=True, training_updates=0,
        evaluation_samples=[dict(response='unchanged', seed=100000, sample=0)])
    source = tmp_path/'source.json'
    source.write_text(json.dumps(original))
    previous = protocol.EVAL_SEEDS
    def heldout(scope, rows):
        assert protocol.EVAL_SEEDS == module.SEEDS
        return [dict(valid_function=False, puzzles=[], success_rate=0)]
    monkeypatch.setattr(protocol, 'heldout', heldout)
    result = module.rescore({}, original, tmp_path/'output.json', source)
    assert result['passed'] and result['evaluation_board_seeds'] == list(range(30000,30064))
    assert result['evaluation_samples'][0]['heldout_reward'] == -22.
    assert original == json.loads(source.read_text()) and protocol.EVAL_SEEDS == previous
    def broken(*args):
        raise RuntimeError('execution failed')
    monkeypatch.setattr(protocol, 'heldout', broken)
    with pytest.raises(RuntimeError, match='execution failed'):
        module.rescore({}, original, tmp_path/'failure.json', source)
    assert protocol.EVAL_SEEDS == previous
    assert not json.loads((tmp_path/'failure.json').read_text())['passed']


@pytest.mark.parametrize('groups', [2, 16])
def test_batched_evaluation_preserves_independent_g2_rng_streams(monkeypatch, groups):
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_evaluate', HERE / 'grpo_convergence/evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scores = torch.tensor([[.1,.4,.5],[.3,.5,.2],[.6,.3,.1],[.2,.7,.1]]).repeat(groups//2, 1)
    seeds = list(range(100000, 100000+groups))
    expected = []
    with torch.random.fork_rng(devices=[]):
        for seed, pair in zip(seeds, scores.split(2)):
            torch.manual_seed(seed)
            expected.append([torch.multinomial(pair.softmax(-1), 1).flatten() for _ in range(3)])
    sampler = module.PairedSampler(torch, seeds, 'cpu')
    initial = torch.get_rng_state().clone()
    for step in range(3):
        processed = sampler(torch.zeros(2*groups,1,dtype=torch.long), scores)
        assert torch.equal(processed.argmax(-1), torch.cat([pair[step] for pair in expected]))
        assert bool((processed.exp().sum(-1) == 1).all())
    assert torch.equal(torch.get_rng_state(), initial)


def test_frozen_head_vjp_against_fp64_represented_operands(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    from selected_head import create
    def cpu_mm(left, right, out_dtype=None):
        return left.float() @ right.float() if out_dtype is not None else left @ right
    cpu = SimpleNamespace(autograd=torch.autograd, bfloat16=torch.bfloat16, float32=torch.float32,
        autocast=lambda *args, **kwargs: nullcontext(), mm=cpu_mm)
    torch.manual_seed(3407)
    hidden = (torch.randn(2,3,16)*.2).bfloat16().requires_grad_()
    weight = (torch.randn(32,16)*.2).bfloat16()
    targets = torch.tensor([[1,3,8],[4,2,7]])
    incoming = torch.randn(2,3)
    def score(logits):
        return (torch.tanh(logits/30)*30).log_softmax(-1).gather(-1, targets[...,None]).squeeze(-1)
    actual = score(create(cpu)(hidden, weight))
    gradient = torch.autograd.grad(actual, hidden, incoming)[0]
    reference = hidden.detach().double().requires_grad_()
    expected = score(reference @ weight.double().t())
    ideal = torch.autograd.grad(expected, reference, incoming.double())[0]
    assert torch.allclose(actual.double(), expected, atol=1e-6, rtol=1e-6)
    assert (gradient.double()-ideal).norm()/ideal.norm() < .01
    with pytest.raises(ValueError, match='frozen BF16'):
        create(cpu)(hidden, weight.requires_grad_())


def test_forward_trace_leaves_math_and_hooks_unchanged(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import torch
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    from forward_trace import record
    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation='sdpa')
            self.embed_tokens = torch.nn.Embedding(16,8)
            self.embed_tokens.register_buffer('embed_scale', torch.tensor(1.))
            self.layers = torch.nn.ModuleList([torch.nn.Linear(8,8) for _ in range(2)])
            self.norm = torch.nn.LayerNorm(8)
        def forward(self, ids):
            hidden = self.embed_tokens(ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return self.norm(hidden)
    body = Body()
    model = SimpleNamespace(get_base_model=lambda:SimpleNamespace(model=SimpleNamespace(language_model=body)))
    ids = torch.tensor([[1,2,3]])
    with torch.no_grad():
        expected = body(ids)
        result = {}
        with record(model, torch, tmp_path, result, ids):
            actual = body(ids)
        assert torch.equal(actual, expected)
        assert all(not module._forward_hooks for module in body.modules())
        with pytest.raises(RuntimeError, match='test failure'):
            with record(model, torch, tmp_path, result, ids):
                raise RuntimeError('test failure')
        assert all(not module._forward_hooks for module in body.modules())


def test_two_hour_readout_rejects_unverified_resume_time(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE / 'grpo_convergence'))
    monkeypatch.setitem(sys.modules, 'protocol', protocol)
    spec = importlib.util.spec_from_file_location('convergence_intervals', HERE / 'grpo_convergence/readout.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stages = [dict(first_step=1, prior_training_seconds=0., training_seconds=3600.),
        dict(first_step=3, prior_training_seconds=3600., training_seconds=7200.)]
    steps = [dict(step=i+1, elapsed_seconds=t) for i,t in enumerate((0.,3600.,5400.,7200.))]
    module.validate_intervals(stages, steps)
    with pytest.raises(ValueError, match='Missing optimizer'):
        module.validate_intervals(stages[1:], steps[2:])
    stages[1]['prior_training_seconds'] = 3500.
    with pytest.raises(ValueError, match='matching closed predecessor'):
        module.validate_intervals(stages, steps)
