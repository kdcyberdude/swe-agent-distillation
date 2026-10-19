import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_native as controller
from test_inference_adk_31b_mtp_bootstrap import runtime


@pytest.mark.parametrize('drafts', [1, 4])
def test_declared_four_draft_runtime_instead_of_one_token_bootstrap(drafts):
    rows = runtime()
    for r in rows:
        r.update(local_draft_config_hook_installed=True, four_draft_config_hook_installed=True, local_draft_config=None)
    rows[-1].update(drafts=drafts, local_draft_config=dict(target_PP=6, draft_PP=1, draft_TP=1,
        draft_DP=1, actual_global_PP=6, actual_last_PP=True, forced_attention_backend='TRITON_ATTN',
        native_validation_not_bypassed=True))
    if drafts == 4: controller.validate_runtime(rows, after=True)
    else:
        with pytest.raises(ValueError): controller.validate_runtime(rows, after=True)


@pytest.mark.parametrize('failure', ['public_loss', 'repeat_error'])
def test_original_canary_failure_never_launches_native_actors(tmp_path, monkeypatch, failure):
    (tmp_path/'mtp_bootstrap').mkdir()
    def canary(*args, **kwargs):
        if failure == 'repeat_error': raise ValueError('original repeat gate')
        return dict(initialization_and_native_MTP_proof_passed=False)
    monkeypatch.setattr(controller, 'NATIVE_SCREEN', canary)
    def actor(*args, **kwargs): raise AssertionError('Unqualified actor workload')
    monkeypatch.setattr(controller.native, 'campaign', actor)
    with pytest.raises(ValueError):
        controller.screen([], {}, tmp_path, None, clock=lambda: 1., spec={})


def test_actual_inner_builder_cannot_overwrite_canary_phase_or_four_draft_config(tmp_path, monkeypatch):
    def configure(benchmark, *args):
        assert controller.base.EXTENSION == controller.EXTENSION
        benchmark.normalize = lambda *args: dict(vllm_extra_args=['--speculative-config', json.dumps(
            dict(method='mtp', num_speculative_tokens=1))])
        def docker(*args):
            (tmp_path/'request_pipeline_mode.json').write_text(json.dumps(dict(phase='inner_default')))
            return ['frozen_docker']
        benchmark.docker_command = docker
    monkeypatch.setattr(controller, 'NATIVE_CONFIGURE', configure)
    benchmark = SimpleNamespace()
    original = controller.base.EXTENSION
    controller.configure(benchmark, {}, None)
    assert controller.base.EXTENSION == original
    args = benchmark.normalize({})['vllm_extra_args']
    assert json.loads(args[1])['num_speculative_tokens'] == 4
    assert args[-2:] == ['--scheduler-cls', controller.SCHEDULER]
    assert benchmark.docker_command({}, None, tmp_path, 'unused') == ['frozen_docker']
    assert json.loads((tmp_path/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)


def test_four_draft_helper_preserves_target_and_original_one_draft_guard():
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from test_inference_31b_mtp_local_config import Config, Parallel
    from inference_31b_mtp_local_config import local_draft_config
    from inference_31b_mtp4_local_config import local_four_draft_config
    draft = NS(quantization=None, dtype='torch.bfloat16')
    spec = NS(method='mtp', num_speculative_tokens=4, rejection_sample_method='standard', draft_model_config=draft)
    target = Config(Parallel(), NS(quantization='compressed-tensors', dtype='torch.bfloat16'),
        spec, NS(backend=NS(name='TRITON_ATTN')))
    with pytest.raises(ValueError): local_draft_config(target, replace)
    actual = local_four_draft_config(target, replace)
    assert target.parallel_config.pipeline_parallel_size == 6 and actual.parallel_config.pipeline_parallel_size == 1
    assert actual.model_config is draft and actual.speculative_config is spec
    assert actual.attention_config is target.attention_config
