from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_group2_readout as reader


def evidence():
    uuids=[f'gpu{i}' for i in range(6)]
    plan=dict(updates=1,mode='pilot',attention='native_pack',GPU_UUIDs=uuids,group_size=2,
        operation=dict(actual_tokens=[13]*6),root_admission=dict(attempt_id='test'))
    rows=[dict(warmup=i==0,optimizer_step=1,input_tokens=13,target_tokens=1,
               global_loss_contribution=.5,adapter_grad_norm=1.,step_seconds=1.) for i in (0,1)]
    native=dict(optimizer_steps=1,raw_gathers=240,all220_LoRA_gradients=True,cleanup_complete=True,
        rank=0,arithmetic=dict(tokens=13,supervised_tokens=1,useful_model_training_flops_estimate=62))
    value=dict(native_measured_updates=1,rank=0,gpu_UUIDs=uuids,stage='pilot',attention='native_pack',
        run_failed=False,query_thread_stopped=True,actual_event_completion_bounds=True,capture_disabled=False,
        common_start_ns=1,common_end_ns=600_000_000_001,
        ingress=dict(common_start_ns=1,GPU_UUIDs=uuids,window_seconds=600,attempt_id='test'),records=[])
    units=[(f'large_native_layers_{start}_{start+1}',phase,0 if phase=='replay' else 1)
           for start in range(0,60,2) for phase in ('forward','backward','replay')]
    units += [('large_original_selected_head_chunk',phase,1) for phase in ('forward','backward')]
    for i,(unit,phase,flops) in enumerate(units):
        value['records'].append(dict(rank=0,gpu=0,gpu_UUID=uuids[0],completed=True,stream_join_verified=True,
            time_bounds_verified=True,status='complete_actual_query_envelopes',start_ns_min=1,start_ns_max=1,
            end_ns_min=2,end_ns_max=2,event_handles=[2*i,2*i+1],update=1,unit=unit,phase=phase,useful_flops=flops))
    return value,native,rows,0,plan


def test_two_layer_units_keep_complete90_records_and_original_flop_total():
    args=evidence()
    assert reader.validate_observer(*args)
    assert len(args[0]['records'])==92


@pytest.mark.parametrize('fault',['missing_group','extra_credit','replay_credit','missing_head','reused_event'])
def test_two_layer_reader_rejects_missing_work_extra_credit_or_unverified_events(fault):
    args=list(deepcopy(evidence()));records=args[0]['records']
    if fault=='missing_group':records.pop(0)
    elif fault=='extra_credit':records[0]['useful_flops']+=1
    elif fault=='replay_credit':records[2]['useful_flops']=1
    elif fault=='missing_head':records.pop()
    else:records[1]['event_handles']=records[0]['event_handles']
    with pytest.raises(ValueError):reader.validate_observer(*args)
