from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_fresh_transport_readout as m
from benchmarks.training_perf.test_large_sft_fresh_program import program


def fixture():
    stage=program()['records'][1]['stages'][0];rank=stage['physical_gpu']
    case=dict(physical_gpu=rank,page_mapping=[stage['page_mapping'][str(doc)] for doc in range(6)],sequence=stage['operation_sequence'],physical_bundles=stage['peak_live_KV_pages'])
    cases=[None]*6;cases[rank]=case
    plan=dict(cases=cases,source_sha256={},GPU_cap_bytes=12*2**30,rank_host_cap_bytes=2*2**30)
    operations=list(m.memory.operations(case['sequence']))
    checks=[dict(cycle=cycle,document=doc,start=start,end=end,schedule_step=step,different_coordinates=0) for cycle in range(2)
        for step,(phase,doc,start,end) in enumerate(operations) if phase=='backward']
    report=dict(rank=rank,device_index=rank,passed=True,source_sha256={},page_mapping=case['page_mapping'],actual_schedule=[list(row) for row in operations],checks=checks,
        external_physical_bytes=case['physical_bundles']*8*m.memory.memory.PAGE,reserved_virtual_bytes=m.memory.memory.ARENA,minimum_granularity=2**20,
        physical_page_acquires=192,physical_page_releases=192,stale_owner_checks=192,stream_ordered_reuses=192-case['physical_bundles'],pending_read_reuses=1,
        peak_live_page_bundles=case['physical_bundles'],rolling_mapping_API_calls=0,live_storage_cleanup_rejected=True,all_mappings_handles_and_reservations_released=True,
        external_physical_bytes_after_cleanup=0,peak_Torch_reserved_plus_external_bytes=3*2**30,peak_host_RSS_bytes=2**30,full_model_memory_admitted=False,MFU_qualified=False)
    return report,plan,rank


def test_all_prefixes_and_natural_tails_require_complete_memory_cleanup():
    report,plan,rank=fixture();result=m.memory_rank(report,plan,rank)
    assert result['backward_prefix_checks']==384 and result['all_resources_released']


@pytest.mark.parametrize('fault',['duplicate','tail','pending','cleanup'])
def test_zero_difference_flags_cannot_hide_incomplete_lifetimes(fault):
    report,plan,rank=fixture()
    if fault=='duplicate':report['checks'][0]=deepcopy(report['checks'][1])
    elif fault=='tail':report['checks'][0]['end']+=1
    elif fault=='pending':report['pending_read_reuses']=0
    else:report['external_physical_bytes_after_cleanup']=1
    with pytest.raises(AssertionError):m.memory_rank(report,plan,rank)
