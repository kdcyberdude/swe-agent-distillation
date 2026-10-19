"""Full observer and auxiliary producers select the identical prepared replay policy."""
from pathlib import Path

import small_sft62_static_replay_observed_worker as observed
import small_sft62_static_replay_counters as counters
import small_sft62_all_rms_observed_worker as original

HERE = Path(__file__).parent


def test_observer_changes_only_owned_replay_cache():
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    actual = observed.recipe_source(source)
    assert actual.replace("'../small_sft62_static_replay_cache.py'","'../small_sft_compressed_mlp_scratch_cache.py'",1)==original.recipe_source(source)
    assert 'small_sft62_all_rms_binding' in actual
    compile(actual,'static_replay_observer','exec')


def test_original_counter_and_full_window_gates_retained(tmp_path):
    controller = counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    scope = controller.__globals__
    assert scope['_WORKER'].name == 'small_sft62_static_replay_observed_worker.py'
    assert 'process.wait(timeout=45)' in counters.controller_source()
    assert 'time.sleep(15)' in counters.controller_source()
    assert 'pids.update(read(path)' in counters.controller_source()
    for key in ('analyze','screen_analyze'):
        assert 'proofs' in scope[key].__code__.co_varnames
    assert controller.__globals__['BUILD']==tmp_path


def test_auxiliary_activation_restores_recipe_and_rms_owners(monkeypatch):
    from contextlib import contextmanager
    import small_sft62_static_replay_aux_worker as auxiliary
    @contextmanager
    def binding(*args,**kwargs):
        yield dict(restored=True)
    monkeypatch.setattr(auxiliary.rms,'binding',binding)
    before = auxiliary.shared.recipe_source
    with auxiliary.activation() as states:
        assert auxiliary.shared.recipe_source is observed.recipe_source
        with auxiliary.rms.binding(None,None): pass
        assert states == [dict(restored=True)]
    assert auxiliary.shared.recipe_source is before
    assert auxiliary.rms.binding is binding
