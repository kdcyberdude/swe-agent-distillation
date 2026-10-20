import json
from pathlib import Path

import pytest

import small_sft62_gradient_batch_observed_worker as observed
import small_sft62_all_rms_observed_worker as native
import small_sft62_gradient_batch_counters as counters


def test_observer_only_changes_validation_and_original_collector_guards_survive(tmp_path):
    source = Path(observed.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    text = observed.recipe_source(source)
    inverse = text.replace('    import small_sft62_gradient_batch as gradient_batch\n','',1).replace(
        '    source = gradient_batch.runner_source(source)\n','',1).replace(
        ', _configure_gradient_validation=gradient_batch.install_runner','',1)
    assert inverse==native.recipe_source(source)
    compile(text,'batch_observed_recipe','exec')
    controller = counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert controller.__globals__['_WORKER'].name=='small_sft62_gradient_batch_observed_worker.py'
    assert 'time.sleep(15)' in counters.controller_source()
    assert 'process.wait(timeout=45)' in counters.controller_source()


def test_average_requires_complete_strictly_above62_and_does_not_relabel_minutes():
    def report(complete,average):
        return dict(complete_measurement=complete,all_windows_over_62_pct=False,
            useful_FLOPs={'whole':{'full_six_hardware':{'MFU_lower_pct':average}}})
    for complete,value,expected in [(True,62.01,True),(True,62,False),(False,63,False)]:
        result = counters.qualify_average(report(complete,value),screen=False)
        assert result['goal_average_qualified']==expected and result['all_windows_over_62_pct'] is False
    assert not counters.qualify_average(report(True,63),screen=True)['goal_average_qualified']


def test_actual_gradient_proof_rejects_missing_reference_or_calls(tmp_path):
    for rank in range(6):
        (tmp_path/f'rank{rank}.gradient-batch.json').write_text(json.dumps(dict(passed=True,calls=3,audited_gradients=100)))
    assert len(counters.validation_proofs(tmp_path,2))==6
    (tmp_path/'rank0.gradient-batch.json').write_text(json.dumps(dict(passed=True,calls=2,audited_gradients=100)))
    with pytest.raises(ValueError,match='Actual original100gradient'):counters.validation_proofs(tmp_path,2)
