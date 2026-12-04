import json
from pathlib import Path

import pytest

import small_sft62_all_rms_observed_worker as baseline
import small_sft62_phase_energy_observed_worker as observer
import small_sft62_phase_energy_aux_worker as auxiliary
import small_sft62_phase_energy_counters as counters
import small_sft62_phase_energy_cold as cold


def test_original_full_observer_inverse_and_RAM_owner_failure_restoration(tmp_path):
    source=Path(observer.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    text=observer.recipe_source(source)
    inverse=text.replace('    import small_sft62_phase_energy as phase_energy\n','',1).replace(
        '    source = phase_energy.runner_source(source)\n','',1).replace(
        ', _configure_phase_energy=phase_energy.install_runner','',1)
    assert inverse==baseline.recipe_source(source)
    compile(text,'phase_energy_observed_recipe','exec');compile(cold.train_source(),'phase_energy_cold_RAM_producer','exec')
    old_source,old_binding=auxiliary.shared.recipe_source,auxiliary.rms.binding
    with pytest.raises(RuntimeError,match='CPU owner failure'):
        with auxiliary.activation():
            assert auxiliary.shared.recipe_source(source)==text
            raise RuntimeError('CPU owner failure')
    assert auxiliary.shared.recipe_source is old_source and auxiliary.rms.binding is old_binding
    controller=counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert controller.__globals__['_WORKER'].name=='small_sft62_phase_energy_observed_worker.py'
    assert 'time.sleep(15)' in counters.controller_source() and 'process.wait(timeout=45)' in counters.controller_source()


def test_only_phase_energy_may_be_unmeasured_and_every_native_hash_remains(tmp_path):
    for rank in range(6):
        (tmp_path/f'rank{rank}.phase-energy.json').write_text(json.dumps(dict(phase_records=6,omitted_phase_snapshot_calls=12,whole_update_snapshots_unchanged=True,gradient_checks_and_hashes_unchanged=True)))
        phase=dict(method='Per-phase energy not collected',joules=None,mean_gpu_board_watts=None,per_gpu_joules={'GPU-test':None})
        rows=[dict(gradient_sha256='0'*64,energy={'method':'NVML cumulative GPU board energy'},phase_energy={'forward':[phase],'backward':[phase]}) for _ in range(3)]
        (tmp_path/f'rank{rank}.json').write_text(json.dumps({'rows':rows}))
    assert len(counters.validation_proofs(tmp_path,2))==6
    path=tmp_path/'rank0.json';record=json.loads(path.read_text());record['rows'][1]['phase_energy']['forward'][0]['joules']=1.;path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='Unmeasured phase energy'):counters.validation_proofs(tmp_path,2)
