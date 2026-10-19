"""A future quality producer cannot omit or weaken any actual support evidence."""
import json
from pathlib import Path

import pytest

import small_sft62_static_replay_quality as candidate


def test_original_train_and_quality_contract_change_only_producer():
    source = candidate.train_source()
    assert source.replace('small_sft62_static_replay_aux_worker.py','small_sft62_all_rms_aux_worker.py',1)==candidate.original.placement.train_source()
    compile(source,'static_replay_train','exec')
    assert 'for seed in (7, 11)' in candidate.original.main_source()
    assert "for mode in ('native', 'current')" in candidate.original.main_source()


@pytest.mark.parametrize('fault',[None,'passed','layers','calls','hot_host_reads','full_three_gradient_GEMMs_retained'])
def test_complete17_support_records_or_fail(tmp_path,fault):
    for rank in range(6):
        record=dict(passed=True,layers=list(range(15,35)),calls=1080,hot_host_reads=0,
            full_three_gradient_GEMMs_retained=True)
        if rank == 4 and fault is not None:
            record[fault] = dict(passed=False,layers=[34],calls=1020,hot_host_reads=1,
                full_three_gradient_GEMMs_retained=False)[fault]
        (tmp_path/f'rank{rank}.static-replay.json').write_text(json.dumps(record))
    if fault is None: assert len(candidate.support_proofs(tmp_path))==6
    else:
        with pytest.raises(ValueError):candidate.support_proofs(tmp_path)
