"""Default-off short native/streamed D256 FW/BW operation screen; no model load."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import traceback

LIMIT_SECONDS=120
MAX_GPU_BYTES=4*2**30
MAX_OUTPUT_BYTES=32*2**20
UUID='GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c'
CANDIDATE_SHA='6c3a49540cd6faba90ad0bf61a9c885f17d91a1520591506984142807ee33ba4'
NATIVE_SHA='43666b3dfdab4f0c12b0c2ac2054c3f61cc39f89112f363635eace4941c30beb'
CANDIDATE=Path('/input/streamed.py')
NATIVE=Path('/env/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gemma4_banded_attention.py')
TOLERANCES=dict(FW_relative_L2=.01,BW_relative_L2=.02,max_error_over_reference_RMS=.25,
    FP32_FP64_FW_relative_L2=1e-5,FP32_FP64_BW_relative_L2=1e-4)
CASES=[dict(name='first_short',B=1,S=97,w=1024),dict(name='exact_block',B=1,S=1024,w=1024),
       dict(name='tail_one',B=1,S=1025,w=1024),dict(name='two_row_two_boundary_tail',B=2,S=2049,w=1024)]


def accurate(metrics):
    return len(metrics)==4 and all(m['finite'] and math.isfinite(m['relative_L2']) and
        m['relative_L2']<=(TOLERANCES['FW_relative_L2'] if i==0 else TOLERANCES['BW_relative_L2']) and
        m['normalized_quantiles'][-1]<=TOLERANCES['max_error_over_reference_RMS'] for i,m in enumerate(metrics))


def qualify_result(result):
    return (result.get('closed') is True and 'error' not in result and result.get('reference_sanity',{}).get('passed') is True
        and result.get('mask_gate',{}).get('passed') is True and len(result.get('cases',[]))==len(CASES)
        and all(row.get('passed') is True and accurate(row['native_errors']) and accurate(row['candidate_errors'])
                for row in result['cases']) and result.get('repeat',{}).get('passed') is True
        and accurate(result['repeat']['reference_errors']) and result.get('max_Torch_allocated_bytes',MAX_GPU_BYTES+1)<=MAX_GPU_BYTES)


def report_quantiles(torch, scaled):
    """Exact CPU percentiles; avoid Torchquantile's2^24 sorted-length limit."""
    assert scaled.device.type=='cpu' and scaled.ndim==1 and scaled.numel()>0
    probabilities=[.5,.9,.99,.999,1.]
    if scaled.numel()<=1<<24:
        return torch.quantile(scaled,torch.tensor(probabilities,dtype=scaled.dtype)).tolist()
    values=[];size=scaled.numel()
    for probability in probabilities[:-1]:
        rank=probability*(size-1);lower=math.floor(rank);upper=math.ceil(rank)
        low=scaled.kthvalue(lower+1).values.item()
        high=scaled.kthvalue(upper+1).values.item() if upper!=lower else low
        values.append(low+(high-low)*(rank-lower))
    values.append(scaled.max().item())
    return values


def load_pinned(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,str(path)
    spec=importlib.util.spec_from_file_location(path.stem.replace('-','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def run(args):
    import torch
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='baseline32k_large_banded_prefill_operation_v1',closed=False,passed=False,cases=[],
        tolerances=TOLERANCES,scope='Primitive FW/BW and native mask gate only; no training/31Kfit/performance/MFU claim',
        candidate_source_sha256=CANDIDATE_SHA,native_source_sha256=NATIVE_SHA,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def publish():
        raw=json.dumps(report,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<MAX_OUTPUT_BYTES
        temporary=args.output/'result.tmp';temporary.write_text(raw);os.replace(temporary,args.output/'result.json')
    def deadline():assert time.monotonic()-began<LIMIT_SECONDS,'Bounded operation120s deadline'
    def error_metrics(value,reference):
        c=value.detach().to(device='cpu',dtype=torch.float64);r=reference.double();delta=c-r
        norm=r.norm().item();rms=r.square().mean().sqrt().item();scaled=delta.abs().flatten()/max(rms,1e-30)
        quantiles=report_quantiles(torch,scaled)
        index=int(scaled.argmax());coordinate=[];remaining=index
        for width in reversed(r.shape):coordinate.insert(0,remaining%width);remaining//=width
        return dict(finite=bool(torch.isfinite(c).all()),relative_L2=delta.norm().item()/max(norm,1e-30),
            normalized_quantiles=quantiles,worst=dict(coordinate=coordinate,reference=r.flatten()[index].item(),
            candidate=c.flatten()[index].item(),normalized_error=quantiles[-1]))
    def reference(values,w,dtype):
        # Verification-only CPU tensors. Analytic VJPs in bounded query tiles;
        # no full SxS score, GPUFP64 or model/learner offload.
        q,k,v,g=[x.to(dtype) for x in values];B,H,S,D=q.shape
        y=torch.empty_like(q);dq=torch.zeros_like(q);dk=torch.zeros_like(k);dv=torch.zeros_like(v)
        for q0 in range(0,S,128):
            deadline();q1=min(S,q0+128);k0=max(0,q0-w+1);k1=q1
            qc=q[:,:,q0:q1];gc=g[:,:,q0:q1]
            kc=k[:,:,k0:k1].repeat_interleave(2,1);vc=v[:,:,k0:k1].repeat_interleave(2,1)
            qi=torch.arange(q0,q1)[:,None];ki=torch.arange(k0,k1)[None,:]
            mask=(ki<=qi)&(ki>qi-w)
            scores=qc@kc.transpose(-2,-1);prob=scores.masked_fill(~mask,float('-inf')).softmax(-1)
            y[:,:,q0:q1]=prob@vc
            dp=gc@vc.transpose(-2,-1);ds=prob*(dp-(dp*prob).sum(-1,keepdim=True))
            dq[:,:,q0:q1]=ds@kc
            dkc=ds.transpose(-2,-1)@qc;dvc=prob.transpose(-2,-1)@gc
            dk[:,:,k0:k1]+=dkc.reshape(B,16,2,k1-k0,D).sum(2)
            dv[:,:,k0:k1]+=dvc.reshape(B,16,2,k1-k0,D).sum(2)
        return [y,dq,dk,dv]
    def operation(function,values,w):
        q,k,v=[x.to('cuda').detach().requires_grad_() for x in values[:3]]
        incoming=values[3].to('cuda').transpose(1,2)
        y=function(q,k,v,w,1.0,0.0,2)
        assert y.shape==(q.shape[0],q.shape[2],32,256)
        y.backward(incoming);torch.cuda.synchronize();deadline()
        outputs=[y.detach().transpose(1,2).cpu(),q.grad.cpu(),k.grad.cpu(),v.grad.cpu()]
        assert torch.cuda.max_memory_allocated()<=MAX_GPU_BYTES,'4GiB allocated operation bound'
        return outputs
    try:
        assert args.expected_uuid==UUID and args.expected_sm=='8.9' and os.environ['CUDA_VISIBLE_DEVICES']==UUID
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
        prop=torch.cuda.get_device_properties(0)
        assert str(prop.uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        assert torch.cuda.mem_get_info()[0]>MAX_GPU_BYTES+512*2**20 and len(os.sched_getaffinity(0))==2
        assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        native=load_pinned(NATIVE,NATIVE_SHA);candidate=load_pinned(CANDIDATE,CANDIDATE_SHA).create_candidate(torch)
        report.update(device=prop.name,SM=[8,9],UUID=UUID,torch_version=torch.__version__,
            backend_policy={k:getattr(torch.backends.cuda,k)() for k in ['flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled']},
            input_contract='Once representedBF16 Q/K/V; identical FP32incomingG; original Torch BF16-output autograd gradient casts retained in both routes',
            numerical_reference='CPUFP32 blocked analyticattention and group2 VJP, querytile<=128, SAME represented inputs/incomingG; CPUFP64tinycase sanity only')
        # Exact original predicate qualifies real masks and rejects every negative;
        # private imported original module owns its cache, installed source unchanged.
        S=17;w=8;qi=torch.arange(S,device='cuda')[:,None];ki=torch.arange(S,device='cuda')[None,:]
        good=((ki<=qi)&(ki>qi-w))[None,None].clone()
        negatives=[]
        for name,row,col,val in [('missing_allowed',3,3,False),('extra_future',3,4,True),('padded_lastkey',16,16,False)]:
            mask=good.clone();mask[0,0,row,col]=val
            negatives.append(dict(name=name,rejected=native._mask_is_plain_band(mask,S,w) is False))
        negatives.append(dict(name='per_head',rejected=native._mask_is_plain_band(good.expand(1,32,S,S),S,w) is False))
        negatives.append(dict(name='unequal_QK',rejected=native._mask_is_plain_band(good[:,:,:,:-1],S,w) is False))
        report['mask_gate']=dict(passed=native._mask_is_plain_band(good,S,w) is True and all(x['rejected'] for x in negatives),
            original_positive=True,negative_cases=negatives,scope='UNCHANGED native predicate; no forced verdict or router interception')
        assert report['mask_gate']['passed'];del good,mask,qi,ki
        torch.cuda.reset_peak_memory_stats();publish()
        for index,case in enumerate(CASES):
            deadline();row=dict(case,passed=False);report['cases'].append(row);report['stage']=case['name']+':reference';publish()
            B,S,w=case['B'],case['S'],case['w'];generator=torch.Generator(device='cpu').manual_seed(20261013+index)
            shapes=[(B,S,32,256),(B,S,16,256),(B,S,16,256)]
            values=[torch.randn(shape,generator=generator).to(torch.bfloat16).permute(0,2,1,3) for shape in shapes]
            values.append(torch.randn((B,S,32,256),generator=generator).permute(0,2,1,3))
            ref=reference(values,w,torch.float32)
            if index==0:
                high=reference(values,w,torch.float64);metrics=[error_metrics(a,b) for a,b in zip(ref,high)]
                report['reference_sanity']=dict(passed=all(x['finite'] and x['relative_L2']<=(1e-5 if i==0 else 1e-4) for i,x in enumerate(metrics)),errors=metrics)
                assert report['reference_sanity']['passed'];del high
            report['stage']=case['name']+':native';publish()
            control=operation(native._banded_sdpa_core,values,w);native_errors=[error_metrics(a,b) for a,b in zip(control,ref)]
            row['native_errors']=native_errors;del control;torch.cuda.empty_cache();publish()
            report['stage']=case['name']+':candidate';publish()
            output=operation(candidate,values,w);candidate_errors=[error_metrics(a,b) for a,b in zip(output,ref)]
            row.update(candidate_errors=candidate_errors,passed=accurate(native_errors) and accurate(candidate_errors),
                query_shape=list(values[0].shape),key_shape=list(values[1].shape),query_stride=list(values[0].stride()),key_stride=list(values[1].stride()),
                seed=20261013+index,maximum_reference_score_elements=B*32*128*(w+127))
            if index==0:
                again=operation(candidate,values,w);repeat_metrics=[error_metrics(a,b) for a,b in zip(again,ref)]
                report['repeat']=dict(passed=accurate(repeat_metrics),reference_errors=repeat_metrics,
                    exact_equal=[torch.equal(a,b) for a,b in zip(again,output)],scope='Accuracy and repeatability separate; hashes do not gate numeric qualification')
                del again
            del values,ref,output;torch.cuda.empty_cache();publish()
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-began,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved())
        report['passed']=qualify_result(report);publish()
    print(json.dumps(dict(passed=report['passed'],result=str(args.output/'result.json'))))
    return 0 if report['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--expected-uuid');parser.add_argument('--expected-sm',choices=['8.9'])
    args=parser.parse_args()
    if args.run:
        assert args.output is not None and args.expected_uuid and args.expected_sm
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
