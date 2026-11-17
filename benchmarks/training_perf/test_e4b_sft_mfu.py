import pytest

from benchmarks.training_perf.e4b_sft_mfu import training_work, interval_work, readout


def config():
    return dict(model_type='gemma4_text',hidden_size=2,intermediate_size=3,
        num_hidden_layers=1,layer_types=['full_attention'],num_kv_shared_layers=0,
        global_head_dim=2,head_dim=2,num_attention_heads=1,num_global_key_value_heads=1,
        num_key_value_heads=1,attention_k_eq_v=False,use_double_wide_mlp=False,
        hidden_size_per_layer_input=1,vocab_size=5,sliding_window=4)


def test_frozen_base_counts_forward_and_input_gradient_without_base_weight_gradient():
    work=training_work(config(),4,2,7)
    assert work == dict(frozen_projections=640,attention=240,supervised_head=80,lora=168,total=1128)


def test_independent_sequences_never_earn_cross_sequence_attention_or_padding_credit():
    a=training_work(config(),4,2,7)
    b=training_work(config(),5,1,7)
    joined=training_work(config(),9,3,7)
    assert a['frozen_projections']+b['frozen_projections']==joined['frozen_projections']
    assert a['attention']+b['attention']<joined['attention']
    assert a['supervised_head']+b['supervised_head']==joined['supervised_head']


def test_window_counts_only_complete_updates_and_includes_the_entire_wall_interval():
    events=[dict(event='optimizer_step',host_begin=a,host_end=b,useful_matrix_flops=f,
                 input_tokens=8,target_tokens=2) for a,b,f in [(0,5,10),(5,8,20),(8,11,30),(12,15,40)]]
    result=interval_work(events,5,15,peak=10)
    assert result['useful_matrix_flops']==90
    assert result['complete_updates']==3
    assert result['mfu_percent']==pytest.approx(90)
    assert result['processed_tokens_per_second']==pytest.approx(2.4)
    assert interval_work(events,6,14,peak=10)['useful_matrix_flops']==30


def test_omitted_work_cannot_inflate_executed_useful_mfu():
    event=dict(event='optimizer_step',host_begin=0,host_end=10,input_tokens=100,target_tokens=4,
        useful_matrix_flops=40,dense_reference_matrix_flops=100)
    result=interval_work([event],0,10,peak=1)
    assert result['mfu_percent']==400
    assert result['dense_reference_equivalent_mfu_percent']==1000
    assert result['processed_tokens_per_second']==10


@pytest.mark.parametrize('seconds,covered',[(30,True),(600,False)])
def test_sustained_target_requires_600_seconds_and_matching_telemetry(tmp_path,seconds,covered):
    import json
    events=[dict(event='optimizer_step',host_begin=i*10,host_end=(i+1)*10,
                 useful_matrix_flops=209.5e12*10,input_tokens=100,target_tokens=10)
            for i in range(70)]
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in events))
    csv=tmp_path/'telemetry.csv'
    start=0 if covered else 1000
    csv.write_text('monotonic_seconds,board_power_watts,gpu_busy_pct,memory_busy_pct,pcie_rx_nvml_kb_s,pcie_tx_nvml_kb_s\n'
                   f'{start},500,100,50,1,2\n{start+1000},500,100,50,1,2\n')
    result=readout(tmp_path,csv,seconds)
    assert result['status']=='complete'
    assert result['target_45_percent_met'] is False
