"""Integer token-phase accounting for the original useful SFT matrix work.

Read packed checkpoint metadata only. Count mathematical projections/LoRA,
causal attention and selected head once; omit replay, padding and non-matrix
work. Local dK/dV follow key blocks; global persistent dK/dV follow query blocks.
This is accounting, not evidence of completed execution or measured MFU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

FLOPS=29661715347275776


def checkpoint_spec(path):
    with Path(path).open('rb') as file:
        length=struct.unpack('<Q',file.read(8))[0];assert 0<length<=2**20
        raw=file.read(length);header=json.loads(raw)
    layers=[[] for _ in range(60)]
    for name,value in header.items():
        if not name.startswith('model.language_model.layers.') or not name.endswith('.weight_packed'):continue
        stem=name.removesuffix('.weight_packed');layer=int(stem.split('.')[3]);outputs,packed_inputs=value['shape']
        inputs=packed_inputs*8;scale=header[stem+'.weight_scale']
        assert value['dtype']=='I32' and scale['shape']==[outputs,inputs//32] and inputs%32==0
        layers[layer].append(dict(stem=stem,kind=stem.split('.')[-1],outputs=outputs,inputs=inputs))
    assert sum(map(len,layers))==410
    lora=sum(32*(entry['inputs']+entry['outputs']) for rows in layers for entry in rows if entry['kind'] in ('q_proj','v_proj'))
    assert lora==43827200
    vocab,hidden=header['model.language_model.embed_tokens.weight']['shape'];assert hidden==5376
    return dict(layers=layers,vocab=vocab,hidden=hidden,header_sha256=hashlib.sha256(raw).hexdigest())


def prefix_pairs(tokens,window):
    assert tokens>=0 and (window is None or window>0)
    width=tokens if window is None else min(tokens,window)
    return width*(width+1)//2+(tokens-width)*width


def layer_work(spec,index,total,start,end):
    assert 0<=index<60 and 0<=start<end<=total<=32768
    rows=spec['layers'][index];width=end-start
    frozen_forward=frozen_backward=lora_forward=lora_backward=0
    for entry in rows:
        inputs,outputs,kind=entry['inputs'],entry['outputs'],entry['kind']
        projection=2*width*inputs*outputs;frozen_forward+=projection
        if not (index==0 and kind in ('q_proj','k_proj','v_proj')):frozen_backward+=projection
        if kind in ('q_proj','v_proj'):
            lora_forward+=2*width*32*(inputs+outputs)
            lora_backward+=2*width*inputs*32*(1 if index==0 else 2)+4*width*32*outputs
    heads=32;q=next(row for row in rows if row['kind']=='q_proj');dim=q['outputs']//heads
    local=index%6!=5;window=1024 if local else None
    queries=prefix_pairs(end,window)-prefix_pairs(start,window)
    keys=prefix_pairs(total-start,window)-prefix_pairs(total-end,window)
    attention_forward=4*heads*dim*queries
    attention_backward=heads*dim*(4*queries+(2 if index==0 else 4)*keys) if local else 8*heads*dim*queries
    return dict(forward=frozen_forward+lora_forward+attention_forward,
        backward=frozen_backward+lora_backward+attention_backward,
        frozen_forward=frozen_forward,frozen_backward=frozen_backward,
        lora_forward=lora_forward,lora_backward=lora_backward,
        attention_forward=attention_forward,attention_backward=attention_backward,
        query_pairs=queries,key_pairs=keys)


def document_work(spec,tokens,targets):
    assert 0<targets<tokens
    layers=[layer_work(spec,index,tokens,0,tokens) for index in range(60)]
    head=4*targets*spec['vocab']*spec['hidden']
    return dict(layers=layers,head=head,total=sum(row['forward']+row['backward'] for row in layers)+head)


def extra_first_input_work(spec,tokens):
    rows=[row for row in spec['layers'][0] if row['kind'] in ('q_proj','k_proj','v_proj')]
    frozen=sum(2*tokens*row['inputs']*row['outputs'] for row in rows)
    lora=sum(2*tokens*row['inputs']*32 for row in rows if row['kind'] in ('q_proj','v_proj'))
    attention=2*32*256*prefix_pairs(tokens,1024)
    return dict(frozen_qkv_input_VJP=frozen,LoRA_A_input_VJP=lora,unused_DK=attention,
        total_executed_but_excluded=frozen+lora+attention)


def cohort(spec,examples,stages):
    owners={layer:gpu for gpu,start,end in stages for layer in range(start,end)}
    assert len(owners)==60 and sum(end-start for _,start,end in stages)==60 and set(owners.values())==set(range(6))
    per_gpu={gpu:0 for gpu in range(6)};documents=[]
    head_gpu=owners[59]
    for example in examples:
        tokens=len(example['input_ids']);targets=tokens-example['loss_start'];work=document_work(spec,tokens,targets)
        for layer,row in enumerate(work['layers']):per_gpu[owners[layer]]+=row['forward']+row['backward']
        per_gpu[head_gpu]+=work['head'];documents.append(work)
    total=sum(per_gpu.values());assert total==FLOPS
    return dict(schema='large_sft_token_useful_work_v1',useful_FLOPs_per_update=total,per_physical_GPU=per_gpu,
        per_document_totals=[row['total'] for row in documents],all6_documents=len(documents)==6,
        extra_first_input_work_excluded=sum(extra_first_input_work(spec,len(row['input_ids']))['total_executed_but_excluded'] for row in examples),
        header_sha256=spec['header_sha256'],MFU_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:from .large_sft_token_pipeline_schedule import STAGES
    except ImportError:from large_sft_token_pipeline_schedule import STAGES
    result=cohort(checkpoint_spec(args.checkpoint),json.loads(args.inputs.read_text())['examples'],STAGES)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
