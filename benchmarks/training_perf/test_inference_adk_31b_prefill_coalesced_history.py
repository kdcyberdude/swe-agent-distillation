import pytest

import inference_adk_31b_prefill_coalesced_history as controller


@pytest.mark.parametrize('failure',[False,True])
def test_private_bindings_restored_on_success_or_failure(tmp_path,monkeypatch,failure):
    source=tmp_path/'scheduler.py';source.write_text('# private source\n')
    saved=controller.original.configure,controller.original.screen
    def run(*args):
        assert controller.original.configure is controller.configure and controller.original.screen is controller.screen
        if failure:raise RuntimeError('failed original gate')
        return 'bounded'
    monkeypatch.setattr(controller.original,'run',run)
    spec=dict(coalesced_module=str(source),coalesced_module_sha256=controller.original.mixed.sha(source),scheduler_module=str(source))
    if failure:
        with pytest.raises(RuntimeError):controller.run(None,spec)
    else:assert controller.run(None,spec)=='bounded'
    assert (controller.original.configure,controller.original.screen)==saved
