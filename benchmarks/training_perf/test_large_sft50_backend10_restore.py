import pytest
from benchmarks.training_perf.restart_20261019_retained import large_sft50_restore_backend10_v1 as restore


def target():
    return dict(id=10,type='comfyui_selfstart',enabled=False,status='disabled',
        settings=dict(GPU_ID='6',StartScript='dlbackend/ComfyUI/main.py',ExtraArgs='--port 7006'))


def test_identity_rejects_wrong_backend_GPU_or_port():
    assert restore.identity(target())['id']==10
    for row in (dict(target(),id=9),dict(target(),settings={**target()['settings'],'GPU_ID':'5'}),
        dict(target(),settings={**target()['settings'],'ExtraArgs':'--port 7005'})):
        with pytest.raises(AssertionError):restore.identity(row)


def test_restoration_API_cannot_disable_or_target_another_backend():
    for payload in (dict(backend_id=9,enabled=True),dict(backend_id=10,enabled=False)):
        with pytest.raises(AssertionError):restore.api('ToggleBackend',payload)


def test_missing_explicit_approval_is_rejected_before_application_calls(tmp_path,monkeypatch):
    decision=tmp_path/'approval.json';decision.write_text('{}');monkeypatch.setattr(restore,'DECISION',decision)
    monkeypatch.setattr(restore,'api',lambda *args:pytest.fail('Application API must not run'))
    with pytest.raises(KeyError):restore.main()
