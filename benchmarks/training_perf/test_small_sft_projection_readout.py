"""Tighter enclosures cannot hide incomplete graph inputs or move credited work."""
from copy import deepcopy
import pytest
from benchmarks.training_perf import small_sft_bf16_balanced_readout as readout


def fixture():
    records=[]
    for index in range(142):
        records.append(dict(update=1,gpu=0,completed=True,time_bounds_verified=True,stream_join_verified=True,
          useful_flops=100 if index==0 else 0,unit='small_original_backward_residual'if index==0 else 'original_'+str(index),
          start_ns_min=10,start_ns_max=11,end_ns_min=12,end_ns_max=13,event_handles=[index*2,index*2+1]))
    for index,row in enumerate(records[-35:]):
        row.update(unit='small_original_decoder_projection_VJP_'+str(index),useful_flops=10,
          projection_layer_index=index,projection_input_gradients=2,projection_hidden_and_per_layer_input_completed=True)
    observer=dict(rank=0,gpu_UUIDs=readout.parent.base.UUIDS,common_start_ns=10,native_measured_updates=1,
      actual_event_completion_bounds=True,query_thread_stopped=True,capture_disabled=False,run_failed=False,
      fine_observer_version=4,grouped_scope_size=1,records=records,retained_event_count=284,decoder_projection_brackets=35,
      per_update_useful_conservation=[dict(update=1,backward_residual_flops=100,decoder_projection_backward_flops=350,
        decoder_projection_layers=35,records_expected=142)])
    row=dict(optimizer_step=1,input_tokens=readout.parent.base.TOKENS[0],adapter_grad_norm=1.,global_loss_contribution=.1,
      allocator=dict(num_alloc_retries=0,num_ooms=0))
    return observer,[row,deepcopy(row)]


def test_complete_projection_work_is_accepted():
    observer,rows=fixture();assert readout.validate_records(observer,rows,0,450)==1


@pytest.mark.parametrize('field,value',[
 ('projection_input_gradients',1),('projection_hidden_and_per_layer_input_completed',False),('projection_layer_index',0)])
def test_missing_second_input_or_duplicate_layer_rejected(field,value):
    observer,rows=fixture();observer['records'][-1][field]=value
    with pytest.raises(ValueError):readout.validate_records(observer,rows,0,450)


def test_work_cannot_move_from_residual_to_projection_while_total_stays_constant():
    observer,rows=fixture();observer['records'][0]['useful_flops']-=1;observer['records'][-1]['useful_flops']+=1
    with pytest.raises(ValueError):readout.validate_records(observer,rows,0,450)
