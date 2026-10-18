"""Seed composition changes only the attention provider and keeps shared globals."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_seed11_composition_preserves_original_seed_loader(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    path = HERE / 'small_sft_sparse_score_seed11.py'
    spec = importlib.util.spec_from_file_location('sparse_seed11', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = (HERE / 'small_sft_forward_cache_run.py').read_text()
    original_recipe = module.parent.recipe
    original = module.parent.rewrite(source)
    changed = module.rewrite(source)
    assert changed.replace("'../small_sft_sparse_score_selected.py'",
                           "'small_sft_util50_head_selected.py'", 1) == original
    assert module.parent.recipe is original_recipe
    compile(changed, 'matched_seed11_recipe', 'exec')
