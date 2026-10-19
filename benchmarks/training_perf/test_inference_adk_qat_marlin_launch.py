import json
from types import SimpleNamespace

import pytest

import inference_adk_qat_marlin_launch as launch


def test_cpu_input_is_rejected_before_native_or_cuda_access():
    adapter = launch.Adapter.__new__(launch.Adapter)
    with pytest.raises(AssertionError):
        adapter.run(SimpleNamespace(), SimpleNamespace(shape=(128, 1536), is_cuda=False),
                    None, None, None, SimpleNamespace(shape=(128, 2560)), None, 170, 1)


def test_changed_build_source_is_rejected_before_docker(tmp_path, monkeypatch):
    source = tmp_path / 'source'; source.write_text('changed')
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(source_sha256={str(source): '0' * 64})))
    monkeypatch.setattr(launch.subprocess, 'run', lambda *a, **k: pytest.fail('Docker must not start'))
    with pytest.raises(AssertionError):
        launch.build(plan, tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_build_output_must_stay_on_artifact_disk(tmp_path, monkeypatch):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(source_sha256={}, work=str(tmp_path / 'work'))))
    monkeypatch.setattr(launch.subprocess, 'run', lambda *a, **k: pytest.fail('Docker must not start'))
    with pytest.raises(AssertionError):
        launch.build(plan, tmp_path / 'output')
    assert not (tmp_path / 'work').exists()
