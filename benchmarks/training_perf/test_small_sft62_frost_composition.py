import json
from pathlib import Path

import pytest

import small_sft62_frost_observed_worker as observed
import small_sft62_all_rms_observed_worker as original
import small_sft62_frost_counters as counters
import small_sft62_frost_proofs as proofs
import small_sft62_frost_quality as quality


def test_observer_changes_only_primal_provider_and_counter_guards_preserved(tmp_path):
    text = Path(observed.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    assert observed.recipe_source(text).replace("'../small_sft62_frost_binding.py'",
        "'../small_sft_compressed_mlp_scratch_binding.py'", 1) == original.recipe_source(text)
    controller = counters.configure(build=tmp_path, extension=tmp_path/'unused.so')
    assert controller.__globals__['_WORKER'].name == 'small_sft62_frost_observed_worker.py'
    assert 'process.wait(timeout=45)' in counters.controller_source()
    assert 'time.sleep(15)' in counters.controller_source()
    assert 'pids.update(read(path)' in counters.controller_source()
    compile(quality.train_source(), 'FROST_cold_producer', 'exec')
    assert 'small_sft62_frost_aux_worker.py' in quality.train_source()
    assert 'small_sft62_all_rms_aux_worker.py' not in quality.train_source()


def test_actual_provider_join_rejects_changed_backward_or_call_count(tmp_path, monkeypatch):
    control = tmp_path/'before'; control.mkdir()
    output = tmp_path/'candidate'; output.mkdir()
    monkeypatch.setattr(proofs, 'CONTROL', control)
    for rank in range(6):
        native = dict(VJP_source_sha256='originalVJP', score_source_sha256='originalPack',
            group_heads=1 if rank in (0, 1, 5) else 4, pack_depth=32, compressible_memory=True)
        state = dict(enabled=rank in (0, 1, 5), calls=21 if rank in (0, 1, 5) else 0)
        for folder, provider in [(control, native), (output, dict(native, FROST_primal=state))]:
            (folder/f'rank{rank}.compressed-attention.json').write_text(json.dumps(dict(provider=provider)))
    assert len(proofs.providers(output, 2)) == 6
    path = output/'rank0.compressed-attention.json'; bad = json.loads(path.read_text())
    bad['provider']['VJP_source_sha256'] = 'changed'; path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='Actual full native VJP'):proofs.providers(output, 2)


def test_auxiliary_activation_restores_both_recipe_owners(monkeypatch):
    from contextlib import contextmanager
    import small_sft62_frost_aux_worker as auxiliary
    @contextmanager
    def binding(*args, **kwargs):
        yield dict(restored=True)
    monkeypatch.setattr(auxiliary.rms, 'binding', binding)
    before = auxiliary.shared.recipe_source
    with auxiliary.activation() as states:
        assert auxiliary.shared.recipe_source is observed.recipe_source
        with auxiliary.rms.binding(None, None):pass
        assert states == [dict(restored=True)]
    assert auxiliary.shared.recipe_source is before and auxiliary.rms.binding is binding
