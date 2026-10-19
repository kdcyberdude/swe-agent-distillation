import pytest

import inference_adk_31b_mtp4_cached_isolated_history as controller


@pytest.mark.parametrize('failed', [False, True])
def test_cached_wrapper_preserves_private_bindings_on_success_and_failure(monkeypatch, failed):
    original = controller.base.configure, controller.base.screen
    def run(args, spec):
        assert controller.base.configure is controller.configure and controller.base.screen is controller.screen
        if failed: raise ValueError('original gate')
        return 'complete'
    monkeypatch.setattr(controller.base, 'run', run)
    if failed:
        with pytest.raises(ValueError): controller.run(None, dict(cache_control_phase='A1'))
    else: assert controller.run(None, dict(cache_control_phase='A1')) == 'complete'
    assert (controller.base.configure, controller.base.screen) == original
