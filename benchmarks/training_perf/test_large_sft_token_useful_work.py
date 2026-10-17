import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_token_useful_work as candidate
from benchmarks.training_perf.large_sft_token_pipeline_schedule import STAGES


def spec():
    layers=[]
    for index in range(60):
        query=16384 if index%6==5 else 8192;key=2048 if index%6==5 else 4096
        shapes=dict(q_proj=(query,5376),k_proj=(key,5376),o_proj=(5376,query),
            gate_proj=(21504,5376),up_proj=(21504,5376),down_proj=(5376,21504))
        if index%6!=5:shapes['v_proj']=(4096,5376)
        layers.append([dict(stem=f'model.language_model.layers.{index}.self_attn.{kind}',kind=kind,
            outputs=outputs,inputs=inputs) for kind,(outputs,inputs) in shapes.items()])
    return dict(layers=layers,vocab=262144,hidden=5376,header_sha256='test')


def native_fixture(value):
    path=Path(__file__).parent/'research/baseline32k-large-useful-work-v1.py'
    module_spec=importlib.util.spec_from_file_location('original_useful_work',path)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    def weight(shape,trainable):return SimpleNamespace(shape=shape,requires_grad=trainable,numel=lambda:shape[0]*shape[1])
    modules=[];owner={}
    for index,rows in enumerate(value['layers']):
        for row in rows:
            owner['checkpoint',row['stem']]=row['outputs'],row['inputs']
            if row['kind'] in ('q_proj','v_proj'):
                modules.append((f'text_model.layers.{index}.self_attn.{row["kind"]}',SimpleNamespace(
                    lora_A=SimpleNamespace(weight=weight((32,row['inputs']),True)),
                    lora_B=SimpleNamespace(weight=weight((row['outputs'],32),True)))))
    config=SimpleNamespace(num_hidden_layers=60,num_kv_shared_layers=0,sliding_window=1024,num_attention_heads=32,
        layer_types=['full_attention' if i%6==5 else 'sliding_attention' for i in range(60)])
    policy=SimpleNamespace(text_model=SimpleNamespace(config=config,embed_tokens=SimpleNamespace(weight=weight((262144,5376),False)),
        layers=[SimpleNamespace(self_attn=SimpleNamespace(head_dim=512 if i%6==5 else 256)) for i in range(60)]),
        lm_head=SimpleNamespace(weight=weight((262144,5376),False)),named_modules=lambda:modules)
    return module,policy,SimpleNamespace(shapes=owner)


@pytest.mark.parametrize('tokens,targets',[(11,2),(32101,337),(32212,340)])
def test_all_components_equal_original_native_useful_work_report(tokens,targets):
    value=spec();native,policy,owner=native_fixture(value);expected=native.report(policy,owner,tokens,targets)
    actual=candidate.document_work(value,tokens,targets);rows=actual['layers']
    assert sum(r['frozen_forward']+r['frozen_backward'] for r in rows)==expected['frozen_projection_forward_input_VJP_flops']
    assert sum(r['lora_forward']+r['lora_backward'] for r in rows)==expected['trainable_LoRA_forward_input_weight_VJP_flops']
    assert sum(r['attention_forward']+r['attention_backward'] for r in rows)==expected['causal_window_attention_forward_backward_flops']
    assert actual['head']==expected['selected_head_forward_input_VJP_flops']
    assert actual['total']==expected['useful_model_training_flops_estimate']


@pytest.mark.parametrize('window',[None,3,1024])
def test_query_and_key_block_pairs_match_actual_causal_window_pairs(window):
    total=19;legal=[(query,key) for query in range(total) for key in range(query+1)
        if window is None or query-key<window]
    for start,end in ((0,4),(4,12),(12,19)):
        query_pairs=candidate.prefix_pairs(end,window)-candidate.prefix_pairs(start,window)
        key_pairs=candidate.prefix_pairs(total-start,window)-candidate.prefix_pairs(total-end,window)
        assert query_pairs==sum(start<=query<end for query,key in legal)
        assert key_pairs==sum(start<=key<end for query,key in legal)


@pytest.mark.parametrize('tokens',[32101,32212])
def test_natural_tail_partition_conserves_each_forward_backward_component(tokens):
    value=spec()
    for index in (0,1,5,59):
        full=candidate.layer_work(value,index,tokens,0,tokens)
        chunks=[candidate.layer_work(value,index,tokens,start,min(tokens,start+1024)) for start in range(0,tokens,1024)]
        assert len(chunks)==32
        assert all(sum(row[key] for row in chunks)==amount for key,amount in full.items())


def test_heterogeneous_stage_map_counts_six_documents_once_and_excludes_extra_root_work():
    lengths=[32140,32101,32212,32142,32078,32157];targets=[338]*5+[337]
    examples=[dict(input_ids=[0]*total,loss_start=total-supervised) for total,supervised in zip(lengths,targets)]
    report=candidate.cohort(spec(),examples,STAGES)
    assert sum(report['per_physical_GPU'].values())==report['useful_FLOPs_per_update']==29661715347275776
    assert sum(report['per_document_totals'])==report['useful_FLOPs_per_update']
    assert report['extra_first_input_work_excluded']>0 and report['MFU_qualified'] is False
    assert report['per_physical_GPU'][3]-report['per_physical_GPU'][2]==report['extra_first_input_work_excluded']
