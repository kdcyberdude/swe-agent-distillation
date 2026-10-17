"""Preserve the original seed seam and exact allocation-only selected recipe."""
import importlib.util
from pathlib import Path


def test_seed11_preserves_native_seed_and_storage_scope(monkeypatch):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    spec=importlib.util.spec_from_file_location('compressed_seed11_test',here/'small_sft_compressible_seed11.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    source=(here/'small_sft_forward_cache_run.py').read_text()
    changed=worker.rewrite(source)
    assert "'../small_sft_selective_schedule.py'" in changed
    assert "'../small_sft_compressible_binding.py'" in changed
    assert '_seed11_native=_seed11_native' in changed and 'extension_path=_compressed_extension' in changed
    assert 'with unbind.binding' in changed
    assert worker.rewrite.__globals__['recipe'] is worker.recipe
    assert worker.parent.rewrite.__globals__['recipe'] is not worker.recipe
    assert worker.parent.seed11 is worker.rewrite.__globals__['seed11']
    compile(changed,'compressed_seed11_recipe','exec')
