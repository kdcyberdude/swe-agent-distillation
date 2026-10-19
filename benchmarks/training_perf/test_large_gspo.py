"""GSPO objective and private worker integration regressions; no CUDA access."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from large_gspo_objective import sequence_loss
from large_gspo_run import render_worker


def test_complete_response_ratio_is_not_token_clipping():
    new = torch.tensor([.1, -.1], dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    loss = sequence_loss(new, old, 2.)
    new_gradient, old_gradient = torch.autograd.grad(loss, (new, old), allow_unused=True)
    assert float(loss.detach()) == -2.
    torch.testing.assert_close(new_gradient, torch.tensor([-1., -1.], dtype=torch.float64))
    assert old_gradient is None


@pytest.mark.parametrize('ratio,advantage,expected', [
    (1.01, 1., 0.), (.99, -1., 0.), (.99, 1., -.99), (1.01, -1., 1.01)])
def test_sequence_clipping_gradient(ratio, advantage, expected):
    new = torch.tensor([ratio], dtype=torch.float64).log().requires_grad_()
    sequence_loss(new, torch.zeros_like(new), advantage).backward()
    assert float(new.grad) == pytest.approx(expected)


def test_equal_response_weighting_does_not_weight_by_length():
    short = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    long = torch.zeros(7, dtype=torch.float64, requires_grad=True)
    loss = (sequence_loss(short, torch.zeros_like(short), 1.)
            + sequence_loss(long, torch.zeros_like(long), 1.)) / 2
    loss.backward()
    assert float(short.grad.sum()) == pytest.approx(-.5)
    assert float(long.grad.sum()) == pytest.approx(-.5)


@pytest.mark.parametrize('new,old', [(torch.empty(0), torch.empty(0)),
    (torch.zeros(2, 2), torch.zeros(2, 2)), (torch.zeros(2), torch.zeros(3))])
def test_reject_partial_or_mismatched_response_geometry(new, old):
    with pytest.raises(ValueError):
        sequence_loss(new, old, 1.)


def test_private_worker_changes_only_explicit_seams(monkeypatch):
    monkeypatch.setenv('RL_BASELINE_REPO_ROOT', str(HERE.parents[1]))
    monkeypatch.syspath_prepend(str(HERE / 'rl_baselines'))
    spec = importlib.util.spec_from_file_location('retained_gspo_test_native', HERE / 'rl_baselines/native_qat.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = inspect.getsource(module.run)
    changed = render_worker(source)
    assert 'loss = _gspo_objective.sequence_loss(new, old, advantage) / GROUP' in changed
    assert 'GROUP * len(generated)' not in changed
    assert "objective='GSPO'" in changed
    assert "if plan['mode'] == 'pilot':" in changed
    assert changed.index('actor = factory.make_policy') < changed.index('_gspo_attention.install')
    assert changed.index('_gspo_attention.install') < changed.index('factory.init_policy(policy, base)')
    assert 'qat_actor.refresh' in changed and 'old_logprobs.append(float(logprobs[0, chosen]))' in changed
    assert changed.index('loss.backward()') < changed.index('del loss, new, hidden, ids, positions, old')
    assert changed.index('del loss, new, hidden, ids, positions, old') < changed.index('_gspo_resident.reduce')
    with pytest.raises(ValueError):
        render_worker(source.replace('clip_epsilon=.2', 'clip_epsilon=.3'))


def test_fixed_window_never_uniformly_credits_partial_phases():
    from large_gspo_readout import work_bounds
    events = [dict(start=0., end=100., useful_flops_estimate=200.),
              dict(start=100., end=200., useful_flops_estimate=300.),
              dict(start=200., end=300., useful_flops_estimate=400.)]
    assert work_bounds(events, 100., 200.) == (300., 300.)
    assert work_bounds(events, 150., 250.) == (0., 700.)
    with pytest.raises(ValueError):
        work_bounds([dict(start=1., end=0., useful_flops_estimate=3.)], 0., 3.)


def test_calibration_reward_matches_established_contract_and_keeps_zero_groups():
    from large_gspo_data import components, reward
    confident = 'Probabilities: A=100%, B=0%, C=0%, D=0%\nAnswer: A'
    wrong = 'Probabilities: A=0%, B=100%, C=0%, D=0%\nAnswer: B'
    assert components(confident, 'A') == dict(correctness=1., formatting=.1, calibration=.25)
    assert components(wrong, 'A') == dict(correctness=0., formatting=.1, calibration=0.)
    assert reward([confident, confident], ['A', 'A']) == [1.35, 1.35]
    for vector in ('A=nan%, B=0%, C=0%, D=100%', 'A=101%, B=0%, C=0%, D=-1%',
                   'A=50%, B=0%, C=0%, D=0%'):
        assert components('Probabilities: ' + vector + '\nAnswer: A', 'A')['calibration'] == 0
    assert components(confident + '\n' + confident, 'A')['calibration'] == 0


def test_accuracy_gate_rejects_wrong_vjp_on_represented_inputs():
    from large_gspo_attention import compare
    inputs = [torch.randn(1, h, 5, 8, dtype=torch.bfloat16) for h in (32, 4, 4)]
    incoming = torch.randn(1, 5, 32, 8, dtype=torch.bfloat16)
    def reference(q, k, v, window):
        return torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(8, 1),
            v.repeat_interleave(8, 1), is_causal=True, scale=1.).transpose(1, 2)
    def backward(q, k, v, gradient, window):
        with torch.enable_grad():
            values = [x.double().requires_grad_() for x in (q, k, v)]
            grads = torch.autograd.grad(reference(*values, window), values, gradient.double())
        return tuple(x.to(torch.bfloat16) for x in grads)
    core = SimpleNamespace(forward=lambda q, k, v, window: reference(q.double(), k.double(), v.double(), window).bfloat16(),
        vjp=backward)
    assert compare(torch, core, inputs, incoming, None)['passed']
    core.vjp = lambda *args: tuple(2*x for x in backward(*args))
    assert not compare(torch, core, inputs, incoming, None)['passed']


def test_native_pack_changes_only_length_guards_and_keeps_partial_tiles():
    import large_gspo_native_pack as packed
    core, pointwise, _ = packed.sources()
    assert 'not 1 <= q.shape[2] <= 32768' in core
    assert 'not 1 <= total <= 32768' in pointwise
    compile(core, 'gspo-native-core', 'exec')
    compile(pointwise, 'gspo-pointwise', 'exec')
    for length in [129, 257, 1037, 31488, 31601, 32768]:
        for tile in [256, 1024]:
            blocks = [(start, min(start+tile, length)) for start in range(0, length, tile)]
            assert sum(end-start for start, end in blocks) == length
    with pytest.raises(ValueError):
        packed.create(None)


def test_native_pack_requires_the_deterministic_workspace_before_cuda(monkeypatch):
    import large_gspo_native_pack as packed
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    with pytest.raises(ValueError, match='CUBLAS_WORKSPACE_CONFIG'):
        packed.create(None, enabled=True)


def test_actual_gradient_coverage_requires_both_architectures_without_filtering_zero_groups():
    from large_gspo_readout import actual_input_coverage
    gates = {key: dict(passed=True, incoming_nonzero=True) for key in ['local', 'global']}
    ranks = [dict(rank=0, gpu_sm=[12, 0], gspo_actual_input_gates=gates),
             dict(rank=2, gpu_sm=[8, 9], gspo_actual_input_gates={})]
    assert not actual_input_coverage(ranks)['qualified']
    ranks.append(dict(rank=4, gpu_sm=[8, 9], gspo_actual_input_gates=gates))
    coverage = actual_input_coverage(ranks)
    assert coverage['qualified'] and coverage['qualified_ranks'] == {'SM89': [4], 'SM120': [0]}


def test_milestone_rejects_missing_native_or_incomplete_numerical_evidence():
    from large_gspo_readout import require_paired_numerics
    rows = [dict(passed=True, finite=True, relative_l2=.004) for _ in range(4)]
    gates = [dict(dim=dim, length=length, passed=True, relative_l2_limit=.02,
                  forward_QKV=dict(native=rows, candidate=rows))
             for dim in (256, 512) for length in (129, 257, 1037)]
    require_paired_numerics(dict(gspo_attention_FP64_gates=gates))
    with pytest.raises(ValueError):
        require_paired_numerics({})
    with pytest.raises(ValueError):
        require_paired_numerics(dict(gspo_attention_FP64_gates=gates[:-1]))
    gates[0]['forward_QKV'] = dict(candidate=rows)
    with pytest.raises(ValueError):
        require_paired_numerics(dict(gspo_attention_FP64_gates=gates))


def test_key_split_changes_only_the_explicit_backward_partition():
    import large_gspo_split_attention as split
    import large_sft_attention as base
    changed = split.source()
    assert changed.replace(split.AFTER, split.BEFORE, 1) == inspect.getsource(base._efficient)
    with pytest.raises(ValueError):
        split.create(None)


def test_resident_learner_cannot_be_mistaken_for_a_sampled_performance_run():
    import large_gspo_prepare as preparation
    import large_gspo_resident as resident
    with pytest.raises(ValueError, match='retained-group'):
        preparation.prepare('must-not-create-a-job', resident_learner=True)
    with pytest.raises(ValueError, match='retained-group'):
        resident.initialize(None, None, None, None, dict(replay_groups=[], mode='pilot'), {})


def test_resident_averages_each_response_before_bf16_accumulation():
    from large_gspo_resident import reduce_response
    parameter = torch.nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
    previous = torch.tensor([1., -.5, .001], dtype=torch.bfloat16)
    reduced = torch.tensor([-.996, .25, -.001], dtype=torch.bfloat16)
    parameter.grad = torch.ones_like(parameter) * 30
    def average(torch, dist, policy, *, enabled):
        assert enabled
        parameter.grad = reduced.clone()
        return {}
    binding = SimpleNamespace(modules={'scheduler': SimpleNamespace(mean_allreduce=average)})
    audit = {}
    reduce_response(binding, None, torch, None, [(parameter, previous)], audit)
    assert torch.equal(parameter.grad, reduced + previous)
    assert audit['resident_reductions'][0]['loss_world_size_scale'] == 1


def test_matched_state_assembles_uneven_shards_and_rejects_a_scaled_gradient():
    from large_gspo_state_compare import assemble, error
    reference = torch.arange(64, dtype=torch.float32).reshape(32, 2)
    assert torch.equal(assemble(torch, list(reference.split(6)), reference.shape), reference)
    assert error(torch, reference.bfloat16(), reference)['passed']
    assert not error(torch, reference*6, reference)['passed']
    assert error(torch, torch.zeros(2), torch.zeros(2))['passed']
    assert not error(torch, torch.ones(2)*1e-8, torch.zeros(2))['passed']
    with pytest.raises(ValueError):
        assemble(torch, list(reference.split(6)), (33, 2))


def test_actual_gate_waits_for_a_nonzero_causal_prefix():
    from large_gspo_attention import actual_prefix
    operands = [torch.randn(1, heads, 256, 8) for heads in (32, 4, 4)]
    incoming = torch.zeros(1, 256, 32, 8)
    incoming[:, 200] = 1
    assert actual_prefix(operands, incoming) is None
    incoming[:, 10] = .25
    inputs, gradient = actual_prefix(operands, incoming)
    assert inputs[0].shape[2] == 129 and bool(gradient.ne(0).any())
    assert torch.equal(gradient, incoming[:, :129])


def test_profiler_persists_first_backward_before_a_later_failure(tmp_path):
    from large_gspo_profile import Profile
    calls = []
    class Active:
        def start(self): calls.append('start')
        def stop(self): calls.append('stop')
        def export_chrome_trace(self, path): Path(path).write_text('{}')
    fake = SimpleNamespace(profiler=SimpleNamespace(profile=lambda **kw: Active(),
        ProfilerActivity=SimpleNamespace(CPU='cpu', CUDA='cuda')))
    profile = Profile(dict(profile=True), tmp_path)
    profile.start(fake, 2, 0)
    profile.stop()
    assert (tmp_path/'learner-profile.json').exists()
    assert (tmp_path/'learner-profile-export.json').exists()
    assert profile.active is None
    profile.start(fake, 2, 0)
    profile.finish()
    assert calls == ['start', 'stop']


def test_retained_actor_control_requires_the_actual_same_probe(tmp_path, monkeypatch):
    from large_gspo_actor_control import states
    monkeypatch.setenv('RANK', '0')
    ids = torch.tensor([[1, 2, 3]])
    expected = torch.randn(1, 3, 8, dtype=torch.bfloat16)
    path = tmp_path/'prefill.pt'
    torch.save(dict(input_ids=ids, native=expected), path)
    plan = dict(native_actor_controls=[dict(prefill=str(path))])
    audit = {}
    assert torch.equal(states(plan, torch, ids, decode=False, audit=audit).last_hidden_state, expected)
    assert not audit['native_actor_control_reuse'][0]['native_control_executed_in_current_run']
    with pytest.raises(ValueError):
        states(plan, torch, ids+1, decode=False, audit={})


def test_resident_admission_rejects_a_boolean_without_matched_tensor_evidence(tmp_path):
    from large_gspo_resident import require_admission
    path = tmp_path/'invalid-admission.json'
    path.write_text(json.dumps(dict(passed=True, parameters=[])))
    with pytest.raises(ValueError):
        require_admission(path)


def test_weight_phase_preserves_canonical_bytes_and_rejects_inflight_or_mutated_inputs():
    from large_gspo_resident import before_generation, restore_transport
    from types import SimpleNamespace as S
    value = torch.arange(16, dtype=torch.uint8)
    identity = lambda t: (t.data_ptr(), t._version, t.shape, t.dtype, t.device)
    transport = S(failed=False, rows={0: 'inflight'}, replacement=None,
                  buffers=[dict(state='RETIRED')], canonical={0: (value, identity(value))})
    binding = S(runtime=S(transport=transport, weights=object()),
                state=S(canonical=dict(transport.canonical)), host_canonical=None,
                modules={'transport': S(identity=identity)})
    policy = S(_gspo_resident=binding)
    fake = S(cuda=S(memory_allocated=lambda: 100, empty_cache=lambda: None))
    plan = dict(resident_learner=True, qat_actor_inference=True)
    with pytest.raises(ValueError, match='quiescent'):
        before_generation(plan, policy, fake, {})
    transport.rows.clear()
    original = value.clone()
    before_generation(plan, policy, fake, {})
    assert binding.runtime.transport is None and not binding.state.canonical
    assert torch.equal(binding.host_canonical[0], original)
    binding.host_canonical[0].add_(1)
    with pytest.raises(ValueError, match='Canonical host'):
        restore_transport(binding, None, None, {})


def test_resident_admission_cannot_be_reused_for_different_runtime_sources():
    from large_gspo_resident import require_configuration
    configuration = dict(learner_attention='native_pack', resident_learner=True, reuse_mlp=True)
    proof = dict(candidate_configuration=configuration, candidate_source_sha256={'worker.py': 'abc'},
                 candidate_dependency_sha256={'/dependency.py': 'def'})
    plan = dict(**configuration, sources={'/source/worker.py': 'abc'})
    manifest = dict(source_sha256={'/dependency.py': 'def'})
    require_configuration(proof, plan, manifest)
    plan['sources']['/source/worker.py'] = 'changed'
    with pytest.raises(ValueError, match='runtime source'):
        require_configuration(proof, plan, manifest)


def test_retained_plan_lookup_accepts_the_repository_artifact_symlink(tmp_path):
    from large_gspo_state_compare import source_digest
    actual = tmp_path/'artifacts'
    actual.mkdir()
    (actual/'plan.json').write_text('{}')
    link = tmp_path/'results'
    link.symlink_to(actual, target_is_directory=True)
    manifest = dict(source_sha256={str(link/'plan.json'): 'abc'})
    assert source_digest(manifest, actual/'plan.json') == 'abc'
    with pytest.raises(ValueError):
        source_digest(manifest, tmp_path/'unrelated.json')
