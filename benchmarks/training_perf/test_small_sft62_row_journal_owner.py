import json

import pytest

from small_sft62_row_journal_counters import owner_gate_with_receipt,controller_source


def test_owner_admission_is_delegated_without_new_queries_or_writes(tmp_path):
    snapshot={'gpus':{0:{'owners':[]}},'active_lab_jobs':[]}
    graphics={10};pids={20}
    def gate(s,rank,g,p):
        assert s is snapshot and rank==0 and g is graphics and p is pids
        return 'original-result'
    assert owner_gate_with_receipt(gate,tmp_path,snapshot,0,graphics,pids)=='original-result'
    assert not list(tmp_path.iterdir())
    compile(controller_source(),'counter_with_failure_context','exec')


def test_owner_failure_keeps_original_error_and_records_exact_context(tmp_path):
    gpu={'uuid':'GPU-test','owners':[{'pid':30,'type':'C','name':'unexpected'}]}
    snapshot={'gpus':{0:gpu},'active_lab_jobs':[]}
    error=ValueError('original owner rejection')
    def gate(*args):raise error
    with pytest.raises(ValueError) as caught:
        owner_gate_with_receipt(gate,tmp_path,snapshot,0,{10},{20})
    assert caught.value is error
    receipt=json.loads((tmp_path/'owner-failure.json').read_text())
    assert receipt['observed_gpu']==gpu and receipt['admitted_training_pids']==[20]
    assert receipt['admitted_graphics_pids']==[10] and receipt['active_lab_jobs']==[]
