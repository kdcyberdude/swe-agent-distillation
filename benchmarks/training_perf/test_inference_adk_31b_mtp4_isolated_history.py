from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_isolated_history as controller


@pytest.mark.parametrize('failed', [False, True])
def test_private_binding_restores_without_changing_the_existing_MTP4_controller(monkeypatch, failed):
    original = controller.mtp.configure, controller.mtp.screen
    def run(*args):
        assert controller.mtp.configure is controller.configure and controller.mtp.screen is controller.screen
        if failed: raise ValueError('original gate')
        return 'complete'
    monkeypatch.setattr(controller.mtp, 'run', run)
    if failed:
        with pytest.raises(ValueError): controller.run(None, {})
    else: assert controller.run(None, {}) == 'complete'
    assert (controller.mtp.configure, controller.mtp.screen) == original


def test_original_canary_failure_cannot_start_frozen_histories(tmp_path, monkeypatch):
    (tmp_path/'mtp_bootstrap').mkdir()
    monkeypatch.setattr(controller.mtp, 'NATIVE_SCREEN', lambda *a, **k: dict(initialization_and_native_MTP_proof_passed=False))
    def histories(*args, **kwargs): raise AssertionError('unqualified history request')
    monkeypatch.setattr(controller.histories, 'screen', histories)
    with pytest.raises(ValueError): controller.screen([], {}, tmp_path, None, clock=lambda: 1., spec={})


def test_only_scheduler_selection_changes_after_native_MTP4_configuration(monkeypatch):
    def configure(benchmark, spec, cache):
        benchmark.normalize = lambda *args: dict(vllm_extra_args=['--scheduler-cls', controller.mtp.SCHEDULER,
            '--speculative-config', 'four_native_drafts'])
    monkeypatch.setattr(controller, 'CONFIGURE', configure)
    benchmark = SimpleNamespace()
    controller.configure(benchmark, {}, None)
    assert benchmark.normalize({})['vllm_extra_args'] == ['--scheduler-cls', controller.SCHEDULER,
        '--speculative-config', 'four_native_drafts']
