import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest


@pytest.fixture
def launcher(tmp_path,monkeypatch):
    original = tmp_path/'original_campaign.py'
    original.write_text('def concurrent_campaign(selected):\n    lanes = selected\n    rows = []\n    return lanes\n')
    qat = ModuleType('inference_adk_qat_run')
    qat.__file__ = str(original)
    exec(compile(original.read_text(),str(original),'exec'),qat.__dict__)
    monkeypatch.setitem(sys.modules,'inference_adk_qat_run',qat)
    path = Path(__file__).with_name('inference_adk_interleaved_adk.py')
    spec = importlib.util.spec_from_file_location('fixture_interleaved_adk',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ORIGINAL_RUN_SHA',hashlib.sha256(original.read_bytes()).hexdigest())
    candidate = tmp_path/'interleaved_campaign.py'
    candidate.write_text(original.read_text().replace('    rows = []\n','    lanes = interleave_lanes(lanes)\n    rows = []\n'))
    return module,qat,original,candidate


def test_exact_insertion_changes_only_process_local_submission_order(launcher,monkeypatch):
    module,qat,original,candidate = launcher
    before = original.read_bytes()
    original_function = qat.concurrent_campaign
    calls = []
    def order(lanes):
        calls.append(lanes)
        return list(reversed(lanes))
    monkeypatch.setattr(module,'interleave_lanes',order)
    module.install(candidate)
    lanes = [[dict(instance_id='first')],[dict(instance_id='second')]]
    assert qat.concurrent_campaign(lanes) == list(reversed(lanes)) and calls == [lanes]
    assert original_function(lanes) is lanes
    assert original.read_bytes() == before
    assert qat.concurrent_campaign.__code__.co_filename == str(candidate)


def test_modified_native_source_is_rejected_before_installation(launcher):
    module,qat,original,candidate = launcher
    original_function = qat.concurrent_campaign
    original.write_text(original.read_text()+'# changed\n')
    with pytest.raises(ValueError,match='Original actor campaign source changed'):
        module.install(candidate)
    assert qat.concurrent_campaign is original_function


def test_any_extra_candidate_statement_is_rejected(launcher):
    module,qat,_,candidate = launcher
    original_function = qat.concurrent_campaign
    candidate.write_text(candidate.read_text().replace('    return lanes','    lanes.clear()\n    return lanes'))
    with pytest.raises(ValueError,match='exactly one lane-order insertion'):
        module.install(candidate)
    assert qat.concurrent_campaign is original_function


def test_ambiguous_original_boundary_is_rejected(launcher,monkeypatch):
    module,qat,_,candidate = launcher
    monkeypatch.setattr(module.inspect,'getsource',lambda fn:'    rows = []\n    rows = []\n')
    with pytest.raises(ValueError,match='boundary is ambiguous'):
        module.install(candidate)
