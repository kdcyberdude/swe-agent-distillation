"""CPU regressions for notebook identity, masking and continuation boundaries."""
import importlib.util
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).parent / 'sft_convergence'


def load(name):
    spec = importlib.util.spec_from_file_location('sft_convergence_' + name, HERE / (name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_boundaries_do_not_repeat_exported_minutes():
    function = load('protocol').boundary
    assert [function(value) for value in (0, 599.9, 600, 3610)] == [600, 600, 1200, 4200]


def test_pilot_stop_requires_actual_updates_even_after_slow_compile():
    function = load('protocol').finished
    pilot = dict(pilot_steps=3, segment_seconds=1, prior_training_seconds=0)
    assert not function(pilot, 1, 800.)
    assert function(pilot, 3, 801.)
    resumed = dict(pilot_steps=0, segment_seconds=3600, prior_training_seconds=3610.)
    assert not function(resumed, 200, 7209.)
    assert function(resumed, 201, 7210.)


def test_shifted_response_count_ignores_first_token():
    function = load('protocol').token_count
    assert function(dict(labels=[5, -100, 7, 8, -100])) == 2


def test_corpus_identity_includes_masks_and_order():
    function = load('protocol').corpus_digest
    first = dict(input_ids=[1, 2], labels=[-100, 2])
    second = dict(input_ids=[3, 4], labels=[-100, 4])
    assert function([first, second]) != function([second, first])
    assert function([first]) != function([dict(input_ids=[1, 2], labels=[1, 2])])


def test_exact_resume_checks_dtype_and_optimizer_moments():
    function = load('resume').differences
    state = dict(state={0: dict(exp_avg=torch.tensor([1., 2.]))}, param_groups=[dict(lr=.0002)])
    assert function(state, state) == []
    changed = dict(state={0: dict(exp_avg=torch.tensor([1., 3.]))}, param_groups=[dict(lr=.0002)])
    assert function(state, changed) == ['state.state.0.exp_avg']
    assert function(torch.tensor([1.]), torch.tensor([1.], dtype=torch.float64)) == ['state']


def test_pinned_notebook_configuration_and_shared_horizon():
    module = load('protocol')
    notebook = Path('/alex/gemma_swe_artifacts/convergence_study_20261014/upstream/kaggle-Gemma4_(31B)-Text.ipynb')
    if not notebook.exists():
        pytest.skip('Local pinned upstream artifact is unavailable')
    pilot = module.configuration(notebook, '/output', True)
    study = module.configuration(notebook, '/output')
    assert pilot['max_steps'] == 60 and study['max_steps'] == 10000
    assert {k:v for k,v in pilot.items() if k != 'max_steps'} == {k:v for k,v in study.items() if k != 'max_steps'}
    assert study['gradient_accumulation_steps'] == 4 and study['warmup_steps'] == 5
    assert 'max_length' not in study


def test_unknown_notebook_rejected(tmp_path):
    notebook = tmp_path / 'notebook.ipynb'
    notebook.write_text('{}')
    with pytest.raises(ValueError, match='bytes changed'):
        load('protocol').notebook_config(notebook)


def test_metadata_encodes_dtypes_but_rejects_accidental_tensor_dump(tmp_path):
    import json
    module = load('protocol')
    destination = tmp_path / 'metadata.json'
    module.write(destination, dict(dtype=torch.bfloat16))
    assert json.loads(destination.read_text()) == dict(dtype='torch.bfloat16')
    with pytest.raises(TypeError, match='Tensor'):
        module.write(destination, dict(tensor=torch.tensor([1.])))


def test_saved_layer_port_preserves_primal_and_gradients():
    from functools import partial
    from torch.utils.checkpoint import checkpoint
    module = load('optimized')
    counters = {'3': 0}
    counts = [0, 0]
    weight = torch.randn(7, 5, dtype=torch.float64)
    first = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    second = first.detach().clone().requires_grad_()
    def operation(value, which):
        counts[which] += 1
        return (value @ weight.T).sin()
    native = partial(checkpoint, use_reentrant=False)
    x = native(lambda value: operation(value, 0), first)
    y = module.direct(counters, 3)(lambda value: operation(value, 1), second)
    x.square().sum().backward(); y.square().sum().backward()
    assert torch.equal(x, y) and torch.equal(first.grad, second.grad)
    assert counts == [2, 1] and counters == {'3': 1}
    assert len(module.SAVED) == 15


def test_candidate_assigns_text_to_fast_cards_without_changing_layers():
    module = load('optimized')
    mapping = module.device_map(dict(text_config=dict(num_hidden_layers=60, hidden_size=5376)))
    layers = {key:value for key,value in mapping.items() if key.startswith('model.language_model.layers.')}
    assert len(layers) == 60
    assert {device: list(layers.values()).count(device) for device in (0, 1, 5)} == {0: 20, 1: 20, 5: 20}
    assert mapping['model.language_model.embed_tokens'] == mapping['lm_head'] == 0
    assert mapping['model.vision_tower'] == mapping['model.embed_vision'] == 2
    with pytest.raises(ValueError, match='layout'):
        module.device_map(dict(num_hidden_layers=35, hidden_size=1536))


def test_long_candidate_graph_falls_back_without_changing_vjp():
    from functools import partial
    from torch.utils.checkpoint import checkpoint
    module = load('optimized')
    direct = {'3': 0}; fallback = {'3': 0}
    function = module.bounded_direct(direct, fallback, 3, partial(checkpoint, use_reentrant=False))
    x = torch.randn(1, 1025, 2, requires_grad=True)
    output = function(lambda value: value.square(), x)
    output.sum().backward()
    assert torch.equal(x.grad, 2*x) and direct == {'3': 0} and fallback == {'3': 1}


def test_algorithmic_work_uses_actual_lengths_targets_and_window_geometry():
    module = load('arithmetic')
    spec = dict(projection_flops_per_input_token=7, head_flops_per_target_token=11,
        layers=['sliding_attention', 'full_attention'], heads=2, local_dim=3, global_dim=5, window=2)
    # Four tokens have7 local causal pairs and10 global causal pairs.
    assert module.useful_flops(spec, [4], 2) == 4*7+2*11+12*2*(3*7+5*10)
    assert module.useful_flops(spec, [2, 2], 2) != module.useful_flops(spec, [4], 2)
    assert sum(module.PEAK_TFLOPS) == pytest.approx(1124.1)


def test_mfu_minute_bounds_do_not_spread_boundary_updates(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    module = load('metrics')
    def update(start, stop, work):
        return dict(start_monotonic=start, end_monotonic=stop, useful_matrix_flops_estimate=work,
                    examples=4, input_tokens=100, target_tokens=50)
    result = module.work_bounds([update(0, 70, 700), update(71, 75, 40), update(76, 130, 540)], 60, 120)
    assert result['useful_flops_estimate_lower'] == 40
    assert result['useful_flops_estimate_upper'] == 1280
    assert result['examples'] == 4 and result['boundary_updates'] == 2


def test_bandwidth_uses_real_counter_bounds_and_rejects_missing_coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    module = load('metrics')
    samples = [dict(start_cpu_ns=i*10**9, end_cpu_ns=(i+1)*10**9,
                    metric_values_bytes=[3, 7, 10, 20, 30]) for i in range(5)]
    result = module.byte_bounds(samples, 0, 0, .2, 3.8)
    assert result['full_window_coverage'] and result['contained_samples'] == 2
    assert result['dram_pcie_read_write_GB_s_lower'][0] == pytest.approx(20/3.6e9)
    assert result['dram_pcie_read_write_GB_s_upper'][0] == pytest.approx(40/3.6e9)
    missing = module.byte_bounds(samples[1:], 0, 0, .2, 3.8)
    assert not missing['full_window_coverage'] and missing['dram_pcie_read_write_GB_s_upper'] is None


def test_collector_ready_is_retained_after_other_devices_finish_startup(tmp_path):
    capture = tmp_path/'capture.jsonl'
    capture.write_text('{"type":"ready"}\n'+('{"type":"sample_observation"}\n'*2000)+'{"unfinished":')
    assert load('counters').ready(capture)


def test_only_declared_short_or_long_duration_can_qualify(monkeypatch):
    module = readout(monkeypatch)
    with pytest.raises(ValueError, match='authorized15min'):
        module.load_arm([], 600)
    with pytest.raises(ValueError, match='complete declared'):
        module.load_arm([], 900)


def readout(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    return load('readout')


def test_quality_bootstrap_detects_degraded_candidate(monkeypatch):
    module = readout(monkeypatch)
    rows = [dict(source_index=i, target_tokens=10+i, nll_sum=2*(10+i)) for i in range(128)]
    control = dict(rows=rows)
    improved = dict(rows=[dict(row, nll_sum=row['nll_sum']-.03*row['target_tokens']) for row in rows])
    degraded = dict(rows=[dict(row, nll_sum=row['nll_sum']+.02*row['target_tokens']) for row in rows])
    assert module.paired_quality(control, improved, 100)['passed']
    assert not module.paired_quality(control, degraded, 100)['passed']


def test_quality_rejects_different_response_masks(monkeypatch):
    module = readout(monkeypatch)
    rows = [dict(source_index=i, target_tokens=10, nll_sum=20.) for i in range(128)]
    altered = [dict(row) for row in rows]
    altered[-1]['target_tokens'] = 9
    with pytest.raises(ValueError, match='masks'):
        module.paired_quality(dict(rows=rows), dict(rows=altered))


def test_only_missing_vision_affine_tensors_are_placed():
    module = load('placement')
    original = {'model.vision_tower.patch_embedder': 0, 'model.language_model': 1}
    result = module.complete(original, ['model.vision_tower.patch_embedder.weight',
        'model.language_model.layers.0.weight', 'model.vision_tower.std_bias', 'model.vision_tower.std_scale'])
    assert result == {**original, 'model.vision_tower': 0}
    assert len(original) == 2
    assert module.complete({'': 0}, ['model.vision_tower.std_bias']) == {'': 0}
    with pytest.raises(ValueError, match='other missing'):
        module.complete(original, ['model.other.weight'])


def test_campaign_preserves_closed_failure_instead_of_restarting(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(HERE))
    module = load('campaign')
    monkeypatch.setattr(module, 'QUEUE', tmp_path)
    job = tmp_path / 'jobs/failed'
    job.mkdir(parents=True)
    (job / 'receipt.json').write_text('{"exit_code": 1}')
    with pytest.raises(RuntimeError, match='Retained failed stage'):
        module.closed('failed')
    assert module.admit('failed') == 'failed'


def test_container_checkpoint_maps_to_durable_host_bytes(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    module = load('campaign')
    assert module.host_checkpoint(Path('/alex/job'), '/output/run/trainer/checkpoint-2') == Path(
        '/alex/job/worker/consumer/run/trainer/checkpoint-2')


def test_board_energy_brackets_complete_worker_without_extrapolation(monkeypatch):
    module = readout(monkeypatch)
    samples = [(float(t), float(t*1000)) for t in range(8)]
    result = module.counter_bounds(samples, .2, 6.8)
    assert result == dict(lower_joules=5., upper_joules=7.)
    with pytest.raises(ValueError, match='bracket'):
        module.counter_bounds(samples, -.1, 6.8)
    with pytest.raises(ValueError, match='gap or reset'):
        module.counter_bounds([(0., 0.), (1., 1000.), (5., 5000.), (6., 6000.)], .2, 5.8)
