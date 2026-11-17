import importlib.util
import json
from pathlib import Path

import pytest


SOURCE = Path(__file__).parents[1] / 'official_adk' / 'test_environment.py'
spec = importlib.util.spec_from_file_location('adk_test_environment', SOURCE)
environment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment)


def test_overlay_rejects_changed_existing_packages():
    with pytest.raises(RuntimeError, match='pytest'):
        environment.audit_packages({'pytest': '8.4.2'}, {'pytest': '9.1.1'})
    with pytest.raises(RuntimeError, match='pytest'):
        environment.audit_packages({'pytest': '8.4.2'}, {})
    assert environment.audit_packages({'pytest': '8.4.2'},
        {'pytest': '8.4.2', 'dirty-equals': '0.9.0'}) == {'dirty-equals': '0.9.0'}


def test_context_fails_closed_on_missing_or_conflicting_wheels(tmp_path, monkeypatch):
    monkeypatch.setattr(environment, 'WHEELS', ('dependency.whl',))
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    with pytest.raises(FileNotFoundError, match='dependency.whl'):
        environment.stage_context([first], tmp_path / 'missing', 'sha256:base')
    (first / 'dependency.whl').write_bytes(b'one')
    (second / 'dependency.whl').write_bytes(b'two')
    with pytest.raises(RuntimeError, match='Conflicting'):
        environment.stage_context([first, second], tmp_path / 'conflicting', 'sha256:base')
    output = tmp_path / 'valid'
    manifest = environment.stage_context([first], output, 'sha256:base')
    assert json.loads((output / 'wheels.json').read_text()) == manifest
    assert (output / 'wheels' / 'dependency.whl').read_bytes() == b'one'
    assert (output / 'Dockerfile').read_text().startswith('FROM sha256:base\n')
