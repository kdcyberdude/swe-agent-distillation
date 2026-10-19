"""The diagnostic capture owner and partial receipt survive worker failures."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

import small_sft_host_cache_common_point_binding as candidate


@pytest.mark.parametrize('fail', [False, True])
def test_capture_owner_restores_and_partial_receipt_persists(monkeypatch, tmp_path, fail):
    state = dict(outputs={}, bytes=0, replay=False)
    active = SimpleNamespace(steps={}, output=tmp_path, rank=0)
    @contextmanager
    def binding(*args, **kwargs):
        yield state
    @contextmanager
    def staging(*args):
        metadata = dict(restored=False)
        try:
            yield metadata
        finally:
            metadata['restored'] = True
    @contextmanager
    def capture(*args):
        yield 'local-gradient-observer'
    clears = []
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: clears.append(True)))
    monkeypatch.setattr(candidate.shadow, 'binding', binding)
    monkeypatch.setattr(candidate.shadow, '_active', active)
    monkeypatch.setattr(candidate.shadow, 'capture', capture)
    monkeypatch.setattr(candidate.staging, 'binding', staging)
    try:
        with candidate.binding(torch, None):
            with candidate.shadow.capture(torch, []):
                if fail:
                    raise RuntimeError('partial')
    except RuntimeError as error:
        assert fail and str(error) == 'partial'
    assert clears == [True] and candidate.shadow.capture is capture
    report = json.loads((tmp_path/'rank0.host-cache-control.json').read_text())
    assert not report['complete'] and not report['exact'] and not report['counts_passed']
    assert report['host_cache']['restored'] and report['repetitions'] == []
