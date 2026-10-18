"""Bounded native-repack/decoded-word canary; no owner or model replacement."""
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import sys

try:
    from . import large_sft_run as base
    from . import large_sft_marlin_weight_decode as candidate
    from .large_sft_marlin_resource_prepare import identity
except ImportError:
    import large_sft_run as base
    import large_sft_marlin_weight_decode as candidate
    from large_sft_marlin_resource_prepare import identity


def validate_plan(plan):
    assert plan['devices']==[3,0] and plan['worker_seconds']==120 and plan['GPU_cap_bytes']==2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0
    for key in ('marlin_CPU_geometry','marlin_grouped_CPU_geometry'):
        row=plan[key];assert base.sha(row['path'])==row['sha256']
        proof=base.read(row['path']);assert proof['GPU_stage_or_model_admitted'] is False
    assert base.read(plan['marlin_CPU_geometry']['path'])['all_65536_scale_storage_words_exact']
    assert identity(plan['checkpoint_identity'])==plan['checkpoint_identity']
    assert plan['checkpoint']==plan['checkpoint_identity']['path']
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(base.read(args.plan))
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    assert 'torch' not in sys.modules
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Marlin inverse canary bound')))
    signal.alarm(plan['worker_seconds'])
    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    original=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','marlin_inverse_original_decode')
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,passed=False,records=[],updates=0,GPU_stage_or_model_admitted=False,
        model_integration_admitted=False,MFU_qualified=False,training_quality_qualified=False,
        checkpoint_identity=plan['checkpoint_identity'],scope=__doc__)
    def publish():base.write(args.output/'result.json',report)
    publish()
    def packed_input(words):
        n,k=words.shape;assert k%8==0
        value=torch.zeros((n,k//8),dtype=torch.int64)
        for i in range(8):value|=words[:,i::8].to(torch.int64)<<(4*i)
        return value.to(torch.int32)
    def check(card,label,q,s,indices,groups):
        device=torch.device('cuda',card);q=q.to(device);s=s.to(device);n,kp=q.shape;k=kp*8
        packed=ops.gptq_marlin_repack(q.T.contiguous(),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
        scales=marlin_utils.marlin_permute_scales(s.T.contiguous(),k,n,32,is_a_8bit=False)
        reference=original.decode_weight(q,s);offset=0;checks=[]
        for size in groups:
            actual=candidate.decode(packed,scales,indices,n=size,k=k,group_n=n,offset=offset)
            expected=reference[offset:offset+size]
            assert torch.equal(actual.view(torch.int16),expected.view(torch.int16)),(card,label,offset,'Decoded BF16 differs')
            checks.append(dict(offset=offset,rows=size,all_BF16_words_exact=True,words=actual.numel()))
            offset+=size;del actual,expected
        assert offset==n
        del reference
        timings=None
        if label.startswith('checkpoint'):
            timings={}
            for name,operation in [('original_raw_decode',lambda:original.decode_weight(q,s)),
                ('existing_Marlin_decode',lambda:candidate.decode(packed,scales,indices,n=n,k=k,group_n=n))]:
                for _ in range(3):value=operation()
                torch.cuda.synchronize(device);start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):value=operation()
                stop.record();stop.synchronize();timings[name]=start.elapsed_time(stop)/20000
                del value
        torch.cuda.synchronize(device)
        report['records'].append(dict(physical_gpu=card,label=label,shape=[n,k],checks=checks,
            native_CUDA_repack=True,decode_seconds=timings,peak_Torch_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        publish()
    for card in plan['devices']:
        torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,card)
        indices=candidate.tables(torch,device)
        n,k=512,4096
        words=(torch.arange(n)[:,None]*13+torch.arange(k)[None,:]*7)%16
        scale_words=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(n,k//32)
        check(card,'all_65536_scale_words_all16_nibbles',packed_input(words),scale_words,indices,[n])
        n,k=512,128
        words=(torch.arange(n)[:,None]*3+torch.arange(k)[None,:]*5)%16;words[384:]=words[256:384]
        scales=(torch.arange(n*(k//32),dtype=torch.float32).reshape(n,k//32)%127-63).to(torch.bfloat16)/32
        scales[384:]=scales[256:384]
        check(card,'grouped_QKV_repeated_KV',packed_input(words),scales,indices,[256,128,128])
        with safe_open(plan['checkpoint'],framework='pt',device='cpu') as reader:
            for stem in ('model.language_model.layers.20.mlp.gate_proj','model.language_model.layers.17.self_attn.q_proj'):
                q=reader.get_tensor(stem+'.weight_packed');s=reader.get_tensor(stem+'.weight_scale')
                check(card,'checkpoint.'+stem,q,s,indices,[q.shape[0]])
                del q,s
        del indices,words,scales,scale_words
        gc.collect();torch.cuda.synchronize(device)
        assert torch.cuda.max_memory_reserved(card)<=plan['GPU_cap_bytes']
    assert len(report['records'])==8
    report.update(complete=True,passed=True,all_native_repack_and_decoded_BF16_word_checks_passed=True,
        all65536_scale_words_exact_on_both_architectures=True,all_grouped_QKV_offsets_and_repeated_KV_exact=True,
        arithmetic_changed=False,owner_or_raw_residency_changed=False,actual_SFT_FLOPs_credited=0)
    publish();signal.alarm(0)


if __name__=='__main__':main()
