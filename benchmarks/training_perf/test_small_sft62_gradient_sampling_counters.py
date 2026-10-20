import json
from pathlib import Path

import pytest

import small_sft62_all_rms_observed_worker as baseline
import small_sft62_gradient_sampling_observed_worker as observer
import small_sft62_gradient_sampling_aux_worker as auxiliary
import small_sft62_gradient_sampling_counters as counters
import small_sft62_gradient_sampling_cold as cold


def test_original_observer_and_RAM_producer_restore_owners_and_only_select_sampling(tmp_path):
    source=Path(observer.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    text=observer.recipe_source(source)
    inverse=text.replace('    import small_sft62_gradient_sampling as gradient_batch\n','',1).replace(
        '    source = gradient_batch.runner_source(source)\n','',1).replace(
        ', _configure_gradient_validation=gradient_batch.install_runner','',1)
    assert inverse==baseline.recipe_source(source)
    compile(text,'sampling_observed_recipe','exec');compile(cold.train_source(),'sampling_cold_RAM_producer','exec')
    old_source,old_binding=auxiliary.shared.recipe_source,auxiliary.rms.binding
    with pytest.raises(RuntimeError,match='CPU owner failure'):
        with auxiliary.activation():
            assert auxiliary.shared.recipe_source(source)==text
            raise RuntimeError('CPU owner failure')
    assert auxiliary.shared.recipe_source is old_source and auxiliary.rms.binding is old_binding
    controller=counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert controller.__globals__['_WORKER'].name=='small_sft62_gradient_sampling_observed_worker.py'
    assert controller.__globals__['analyze'].__globals__['validation_proofs'] is counters.validation_proofs


def test_every_training_call_and_exact_hash_or_null_policy_is_required(tmp_path):
    for rank in range(6):
        (tmp_path/f'rank{rank}.gradient-sampling.json').write_text(json.dumps(dict(passed=True,calls=4,audited_gradients=100,logged_repetitions=[0,1,2],unhashed_calls=1)))
        (tmp_path/f'rank{rank}.json').write_text(json.dumps({'rows':[dict(repetition=i,gradient_sha256='0'*64 if i<3 else None) for i in range(4)]}))
    assert len(counters.validation_proofs(tmp_path,3))==6
    path=tmp_path/'rank0.json';rows=json.loads(path.read_text());rows['rows'][3]['gradient_sha256']='0'*64;path.write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='Diagnostic exact hash'):counters.validation_proofs(tmp_path,3)
