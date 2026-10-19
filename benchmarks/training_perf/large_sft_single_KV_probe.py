"""Compare native four-head and isolated one-head frames on both GPU types.

Seeded BF16 geometry inputs, original formulas and query traversal; no training
tokens, transported-helper cost, model memory, quality or useful MFU credit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_single_KV_frame as candidate
except ImportError:
    import large_sft_single_KV_frame as candidate


def validate_plan(plan):
    assert plan['physical_gpus']==[4,0] and len(plan['GPU_UUIDs'])==6
    assert plan['cases']==[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']]
    assert plan['worker_seconds']==240 and plan['host_GiB']==16 and plan['GPU_GiB']==8 and plan['updates']==0
    return plan


def execute(torch,provider,q,k,v,incoming,expected=None):
    total=q.shape[2];heads=k.shape[1];layer=SimpleNamespace(index=41,mode='candidate')
    _,frame=provider(layer,torch,total,q.device);state=layer.statistics[1]
    shapes=dict(forward=(1,total,heads*8,512),dq=tuple(q.shape),dk=tuple(k.shape),dv=tuple(v.shape))
    banks={name:torch.empty(shape,dtype=torch.bfloat16,device='cpu') for name,shape in shapes.items()} if expected is None else None
    checks=0
    def output(name,value,start,end):
        nonlocal checks
        cpu=value.detach().cpu()
        index=(slice(None),slice(start,end)) if name=='forward' else (slice(None),slice(None),slice(start,end))
        if expected is None:
            assert bool(torch.isfinite(cpu).all()),(name,start,'Nonfinite native reference')
            banks[name][index].copy_(cpu)
        else:
            assert torch.equal(cpu.view(torch.int16),expected[name][index].contiguous().view(torch.int16)),(name,start,'Single-head output differs')
            checks+=1
    for start in range(0,total,1024):
        end=min(start+1024,total)
        value=frame.forward(q[:,:,start:end].contiguous(),k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous(),start)
        output('forward',value,start,end);del value
    statistics={}
    for (_,head,start,length),(value,stamp) in state.values.items():
        assert candidate.ownership.identity(value)==stamp
        cpu=value.detach().cpu()
        if expected is None:statistics[head,start,length]=cpu
        else:
            assert head==0 and torch.equal(cpu.view(torch.int32),expected['statistics'][start,length].view(torch.int32))
            checks+=1
    assert len(state.values)==candidate.ownership.planes(total)*heads
    frame.begin_backward()
    for start in reversed(range(0,total,1024)):
        end=min(start+1024,total)
        gradients=frame.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
        for name,value in zip(('dq','dk','dv'),gradients):output(name,value,start,end)
        del gradients,value
    frame.forward_cursor.finish();frame.backward_cursor.finish()
    assert frame.context is None and state.context is None
    report=state.report()
    assert report['stored']==report['consumed']==candidate.ownership.planes(total)*heads
    assert report['remaining_bytes']==report['remaining_entries']==report['warm_duplicates']==report['remote_probability_fallbacks']==0
    expected_release=sum(value.numel()*value.element_size() for value in frame.pending)
    before=torch.cuda.memory_stats()['requested_bytes.all.current'];frame.pending=None
    assert before-torch.cuda.memory_stats()['requested_bytes.all.current']==expected_release
    frame.k=frame.v=None
    if banks is not None:banks['statistics']=statistics
    return banks,dict(word_and_statistics_checks=checks,statistics=report,FP32_pending_requested_bytes_released=expected_release)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    import torch
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240s single-KV proof')));signal.alarm(240)
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],records=[],scope=__doc__,
        actual_SFT_FLOPs_credited=0,MFU_qualified=False,model_integration_admitted=False)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for card in plan['physical_gpus']:
            torch.cuda.set_device(card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,card)
            for total,pattern in plan['cases']:
                gen=torch.Generator(device=card).manual_seed(733+total)
                def values(shape,scale):return torch.randn(shape,device=card,dtype=torch.bfloat16,generator=gen)*scale
                q=values((1,32,total,512),.04);k=values((1,4,total,512),1.0);v=values(k.shape,.1)
                incoming=values((1,total,32,512),.001)
                if pattern=='zero':
                    for value in (q,k,v,incoming):value.zero_()
                    del value
                elif pattern=='outlier':
                    q[:,:,0,0]=1000;k[:,:,0,0]=1000;v[:,:,0,0]=1000;incoming[:,0,:,0]=1
                reference,control=execute(torch,candidate.parent.provider,q,k,v,incoming)
                rows=[]
                for head in range(4):
                    first,last=head*8,(head+1)*8
                    expected=dict(forward=reference['forward'][:,:,first:last],dq=reference['dq'][:,first:last],
                        dk=reference['dk'][:,head:head+1],dv=reference['dv'][:,head:head+1],
                        statistics={(start,length):value for (h,start,length),value in reference['statistics'].items() if h==head})
                    _,proof=execute(torch,candidate.provider,q[:,first:last],k[:,head:head+1],v[:,head:head+1],incoming[:,:,first:last],expected)
                    rows.append(dict(original_physical_head=head,local_head=0,**proof))
                report['records'].append(dict(physical_gpu=card,total=total,pattern=pattern,native=control,heads=rows,
                    full_forward_QKV_gradient_and_FP32_statistics_bytes_exact=True))
                publish();del reference,expected,q,k,v,incoming
                torch.cuda.synchronize(card);torch.cuda.empty_cache()
            assert torch.cuda.max_memory_reserved(card)<=8*2**30
            report.setdefault('GPU_peak_reserved_bytes',{})[str(card)]=torch.cuda.max_memory_reserved(card)
        assert len(report['records'])==8
        report.update(complete=True,passed=True,all32_head_frames_exact_to_native_on_same_GPU=True,
            numerical_scope='No arithmetic orcontraction changed: sameGPUbyteidentity supportsnativeFP64qualificationreuse forunchangedprimitive. This isnotcross-architecture outputidentity, transported-inputproof, helperRPCperformance, actual-modelinput distribution or freshtrainingquality.')
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish()


if __name__=='__main__':main()
