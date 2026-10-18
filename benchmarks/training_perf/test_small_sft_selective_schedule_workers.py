"""Retain the native seed seam and exact observer composition."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location('selective_'+name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed11_preserves_native_helper_and_unbind_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    worker = load('small_sft_selective_schedule_seed11')
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert "'../small_sft_selective_schedule.py'" in changed
    assert '_seed11_native=_seed11_native' in changed and 'with unbind.binding' in changed
    assert worker.rewrite.__globals__['recipe'] is worker.recipe
    assert worker.parent.rewrite.__globals__['recipe'] is not worker.recipe
    assert worker.parent.seed11 is worker.rewrite.__globals__['seed11']
    compile(changed, 'selective_seed11_recipe', 'exec')


def test_profile_only_changes_selected_recipe():
    worker = load('small_sft_selective_schedule_profile_run')
    source = (HERE/'small_sft_unbind_profile_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace('import small_sft_selective_schedule_run as recipe',
                           'import small_sft_unbind_run as recipe', 1) == source
    compile(changed, 'selective_profile_recipe', 'exec')
