"""Native prepared snapshot reuse, including unchanged mmap reload checks."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_prepared_snapshot as reuse


def setup(tmp_path, monkeypatch):
    values = {('checkpoint', (f'group{i}',), (1, 1)):
              (torch.tensor([i], dtype=torch.int32), torch.tensor([.5], dtype=torch.bfloat16))
              for i in range(240)}
    monkeypatch.setattr(reuse.qat_host_cache, 'PREPARED_BYTES', 240*6)
    native = SimpleNamespace(_CPU_CACHE=values, _METRICS={})
    source = tmp_path/'original.pt'
    hashes = reuse.qat_host_cache.snapshot(torch, native, source)
    receipt = reuse.create_receipt(torch, source, reuse.identity(source))
    return source, native, hashes, receipt


def test_reused_snapshot_passes_original_reload_and_preserves_source(tmp_path, monkeypatch):
    source, native, hashes, receipt = setup(tmp_path, monkeypatch)
    original_bytes = source.read_bytes()
    audit = {}
    snapshot = reuse.bind(reuse.qat_host_cache.snapshot, receipt, audit)
    target = tmp_path/'reused.pt'
    assert snapshot(torch, native, target) == hashes
    assert target.is_symlink() and target.resolve() == source
    native._CPU_CACHE = {}
    reuse.qat_host_cache.reload(torch, native, target, hashes)
    assert len(native._CPU_CACHE) == 240
    assert source.read_bytes() == original_bytes
    assert audit['prepared_snapshot_reuse'][0]['all_current_tensor_hashes_exact']


def test_changed_current_tensor_cannot_reuse_snapshot(tmp_path, monkeypatch):
    _, native, _, receipt = setup(tmp_path, monkeypatch)
    snapshot = reuse.bind(reuse.qat_host_cache.snapshot, receipt, {})
    next(iter(native._CPU_CACHE.values()))[1].add_(1)
    target = tmp_path/'must-not-exist.pt'
    with pytest.raises(ValueError, match='tensor bytes differ'):
        snapshot(torch, native, target)
    assert not target.exists()


def test_changed_retained_file_is_rejected_at_binding_and_reuse(tmp_path, monkeypatch):
    source, native, _, receipt = setup(tmp_path, monkeypatch)
    snapshot = reuse.bind(reuse.qat_host_cache.snapshot, receipt, {})
    with source.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='snapshot changed'):
        reuse.bind(reuse.qat_host_cache.snapshot, receipt, {})
    with pytest.raises(ValueError, match='snapshot changed before reuse'):
        snapshot(torch, native, tmp_path/'must-not-exist.pt')
