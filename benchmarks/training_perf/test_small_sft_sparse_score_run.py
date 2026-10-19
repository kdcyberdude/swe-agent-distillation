"""Check private recipe composition and provider ownership without GPUs."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recipe_changes_only_selected_attention(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    worker = load('small_sft_sparse_score_run')
    original = (HERE / 'small_sft_forward_cache_run.py').read_text()
    parent = worker.parent.rewrite(original)
    changed = worker.rewrite(original)
    assert changed.replace("'../small_sft_sparse_score_selected.py'",
                           "'small_sft_util50_head_selected.py'", 1) == parent
    with pytest.raises(ValueError):
        worker.rewrite(changed)


def test_provider_records_one_rewrite_and_restores_ownership(monkeypatch, tmp_path):
    selected = load('small_sft_sparse_score_selected')
    provider = SimpleNamespace(rewrite=lambda source: source + ':candidate')
    original = provider.rewrite
    sentinel = object()

    def create(torch, *, enabled, tile):
        assert enabled is True and tile == 1
        assert provider.rewrite('original') == 'original:candidate'
        return sentinel

    provider.create = create
    monkeypatch.setitem(sys.modules, 'small_sft_sparse_score', provider)
    monkeypatch.setattr(sys, 'argv', ['worker', '--output', str(tmp_path)])
    monkeypatch.setenv('LOCAL_RANK', '2')
    assert selected.create(None, enabled=True, tile=2) is sentinel
    assert provider.rewrite is original
    assert json.loads((tmp_path / 'rank2.sparse-score.json').read_text())['source_rewrites'] == 1
    with pytest.raises(ValueError, match='Original architecture'):
        selected.create(None, enabled=False, tile=2)
