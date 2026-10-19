import pytest

import inference_adk_31b_pipeline_capture as driver


def test_changed_stage_module_stops_before_native_controller(monkeypatch,tmp_path):
    module=tmp_path/'stage.py';module.write_text('changed');called=[]
    monkeypatch.setattr(driver.base,'run',lambda *a:called.append(a))
    with pytest.raises(ValueError,match='stage capture module'):
        driver.run(None,dict(pipeline_worker_module=str(module),pipeline_worker_module_sha256='wrong',scheduler_module=str(tmp_path/'scheduler.py')))
    assert not called


def test_bindings_restore_when_native_capture_fails(monkeypatch,tmp_path):
    module=tmp_path/'stage.py';module.write_text('CPU fixture')
    before=driver.base.configure,driver.base.screen
    def fail(*a):
        assert driver.base.configure is driver.configure and driver.base.screen is driver.screen
        raise RuntimeError('native capture failed')
    monkeypatch.setattr(driver.base,'run',fail)
    with pytest.raises(RuntimeError):
        driver.run(None,dict(pipeline_worker_module=str(module),pipeline_worker_module_sha256=driver.sha(module),scheduler_module=str(tmp_path/'scheduler.py')))
    assert (driver.base.configure,driver.base.screen)==before
