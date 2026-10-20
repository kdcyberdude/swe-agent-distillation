import json
from pathlib import Path

import pytest

import small_sft62_all_rms_observed_worker as baseline
import small_sft62_gradient_graph_observed_worker as observer
import small_sft62_gradient_graph_aux_worker as auxiliary
import small_sft62_gradient_graph_counters as counters
import small_sft62_gradient_graph_cold as cold


def test_full_observer_and_RAM_producer_preserve_original_recipe_and_restore_owners(tmp_path):
    source=Path(observer.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    text=observer.recipe_source(source)
    inverse=text.replace('    import small_sft62_gradient_graph as gradient_batch\n','',1).replace(
        '    source = gradient_batch.runner_source(source)\n','',1).replace(
        ', _configure_gradient_validation=gradient_batch.install_runner','',1)
    assert inverse==baseline.recipe_source(source)
    compile(text,'graph_observed_recipe','exec');compile(cold.train_source(),'graph_cold_RAM_producer','exec')
    old_source,old_binding=auxiliary.shared.recipe_source,auxiliary.rms.binding
    with pytest.raises(RuntimeError,match='CPU owner failure'):
        with auxiliary.activation():
            assert auxiliary.shared.recipe_source(source)==text
            raise RuntimeError('CPU owner failure')
    assert auxiliary.shared.recipe_source is old_source and auxiliary.rms.binding is old_binding
    controller=counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert controller.__globals__['_WORKER'].name=='small_sft62_gradient_graph_observed_worker.py'
    assert controller.__globals__['analyze'].__globals__['validation_proofs'] is counters.validation_proofs


def test_proof_requires_both_actual_audits_and_all_update_calls(tmp_path):
    for rank in range(6):
        (tmp_path/f'rank{rank}.gradient-graph.json').write_text(json.dumps(dict(passed=True,calls=3,audits=2,audited_gradients=100)))
    assert len(counters.validation_proofs(tmp_path,2))==6
    (tmp_path/'rank0.gradient-graph.json').write_text(json.dumps(dict(passed=True,calls=3,audits=1,audited_gradients=100)))
    with pytest.raises(ValueError,match='Actual warmup/update2'):counters.validation_proofs(tmp_path,2)
