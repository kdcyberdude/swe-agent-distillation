"""Default-off short D512 online GQA8 FW/LSE semantics; no model/backward/long-mask screen."""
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
MAX_GPU_BYTES=2*2**30
MAX_OUTPUT_BYTES=32*2**20
CANDIDATE=Path('/input/online-prefill.py')
CANDIDATE_SHA='fb3cb44a6fd9780ce34ae689149acd0b1dd7110b0ef6f2b2bbb4bd44f7c3725b'
CONTROL_BASIS_SHA='60f63242ab2c700b46181684ddd01540cf7cba1e099312041f76a4b3d9fd88ab'
TOLS=dict(forward_relative_L2=.01,maximum_absolute_error_over_reference_RMS=.25,
    FP32_reference_relative_L2_against_FP64=1e-5,LSE_maximum_absolute_error=.005)
CASES=[dict(name='retained_cached',B=1,Q=1,K=129,offset=128,start=0,end=129,seed=20261012,retained=True),
 dict(name='retained_offset_padding',B=1,Q=64,K=96,offset=32,start=4,end=92,seed=20261013,retained=True),
 dict(name='retained_two_row_padding',B=2,Q=16,K=96,offset=80,start=8,end=94,seed=20261014,retained=True),
 dict(name='causal96',B=1,Q=96,K=96,offset=0,start=0,end=96,seed=20261015,retained=False),
 dict(name='causal_tail97',B=1,Q=97,K=97,offset=0,start=0,end=97,seed=20261016,retained=False),
 dict(name='two_row_head_holes_and_empty_tail',B=2,Q=17,K=129,offset=80,start=4,end=97,seed=20261017,retained=False)]


def mask_values(case):
    B,Q,K=case['B'],case['Q'],case['K'];full_head=case['name']=='two_row_head_holes_and_empty_tail'
    out=[]
    for b in range(B):
        heads=[]
        for h in range(32 if full_head else 1):
            rows=[]
            for q in range(Q):
                rows.append([case['start']+(4 if full_head and b==1 else 0)<=k<case['end']-(6 if full_head and b==1 else 0)
                    and k<=case['offset']+q and not(full_head and (q>=Q-2 or (h==4 and k==40))) for k in range(K)])
            heads.append(rows)
        out.append(heads)
    return out


def accurate(row):
    return (row.get('finite') is True and math.isfinite(row.get('relative_L2',float('inf')))
        and row['relative_L2']<=TOLS['forward_relative_L2']
        and row['normalized_error_quantiles'][-1]<=TOLS['maximum_absolute_error_over_reference_RMS'])


def qualify_result(result):
    return (result.get('closed') is True and 'error' not in result and len(result.get('cases',[]))==len(CASES)
        and result.get('reference_sanity',{}).get('passed') is True
        and all(x.get('passed') is True and accurate(x['candidate_errors']) and accurate(x['native_errors'])
            and x['LSE_errors']['passed'] is True for x in result['cases'])
        and result.get('repeat',{}).get('passed') is True and result.get('maximum_Torch_allocated_bytes',MAX_GPU_BYTES+1)<=MAX_GPU_BYTES)


def run(args):
    import torch,triton
    from torch.nn.attention import SDPBackend,sdpa_kernel
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='baseline32k_D512_online_GQA_prefill_forward_v1',closed=False,passed=False,cases=[],tolerances=TOLS,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),candidate_source_sha256=CANDIDATE_SHA,
        retained_control_basis_source_sha256=CONTROL_BASIS_SHA,
        scope='Short primitive FW/LSE only; no backward/model-fit/quality/MFU/DRAM/PCIe/performance promotion',
        precision='BF16 QKV; tensor-core BF16 QK with FP32 scores/m,l,O; BF16 P*BF16 V dot FP32acc; FP32 natural-log LSE; outputBF16',
        reference='Freshly regenerated CPUFP32 grouped explicit allowed-pair oracle on same represented BF16 inputs; retained first-three fixture seeds/source reused, metrics-only receipts do not supply reference arrays',
        verification_transfers='Short operation verification-only tensors/reference on CPU; no production training offload',
        backward=None,model_fit=None,training_quality=None,MFU=None,measured_bandwidth=None)
    def publish():
        raw=json.dumps(report,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<MAX_OUTPUT_BYTES
        temp=args.output/'result.tmp'
        with temp.open('w') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,args.output/'result.json')
    def deadline():assert time.monotonic()-began<LIMIT_SECONDS,'120s short operation deadline'
    def errors(candidate,reference):
        c=candidate.detach().to(device='cpu',dtype=torch.float64);r=reference.detach().double()
        if not bool(torch.isfinite(c).all() and torch.isfinite(r).all()):
            return dict(finite=False,relative_L2=None,normalized_error_quantiles=[None]*5,worst=None)
        delta=c-r;rms=r.square().mean().sqrt().item();scaled=delta.abs().flatten()/max(rms,1e-30)
        quantiles=torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=scaled.dtype)).tolist()
        index=int(scaled.argmax());coordinate=[];remaining=index
        for width in reversed(r.shape):coordinate.insert(0,remaining%width);remaining//=width
        return dict(finite=True,relative_L2=delta.norm().item()/max(r.norm().item(),1e-30),normalized_error_quantiles=quantiles,
            worst=dict(coordinate=coordinate,reference=r.flatten()[index].item(),candidate=c.flatten()[index].item(),normalized_error=quantiles[-1]))
    def reference(values,mask,dtype):
        q,k,v=[x.to(dtype) for x in values];B,H,Q,D=q.shape;K=k.shape[2]
        scores=torch.einsum('bhgqd,bhkd->bhgqk',q.reshape(B,4,8,Q,D),k)
        allowed=mask.expand(B,H,Q,K).reshape(B,4,8,Q,K);scores=scores.masked_fill(~allowed,float('-inf'))
        valid=allowed.any(-1);safe=torch.where(valid[...,None],scores,torch.zeros_like(scores))
        prob=torch.where(valid[...,None],safe.softmax(-1),torch.zeros_like(scores))
        y=torch.einsum('bhgqk,bhkd->bhgqd',prob,v).reshape(B,H,Q,D)
        return y,torch.logsumexp(scores,dim=-1).reshape(B,H,Q)
    def lse_errors(candidate,reference):
        c=candidate.cpu();r=reference.float();valid=torch.isfinite(r)
        exceptional=bool(torch.isneginf(c[~valid]).all())
        finite=bool(torch.isfinite(c[valid]).all());maxabs=(c[valid]-r[valid]).abs().max().item() if bool(valid.any()) and finite else None
        return dict(passed=exceptional and finite and (maxabs is None or maxabs<=TOLS['LSE_maximum_absolute_error']),
            valid_row_count=int(valid.sum()),all_masked_row_count=int((~valid).sum()),all_masked_LSE_negative_inf=exceptional,finite_valid_LSE=finite,maximum_absolute_error=maxabs,natural_log_basis=True)
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']==args.expected_uuid and torch.cuda.device_count()==1
        prop=torch.cuda.get_device_properties(0);sm=tuple(map(int,args.expected_sm.split('.')))
        assert sm in ((8,9),(12,0)) and torch.cuda.get_device_capability()==sm
        assert str(prop.uuid).removeprefix('GPU-').lower()==args.expected_uuid.removeprefix('GPU-').lower()
        assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        assert len(os.sched_getaffinity(0))==2 and torch.cuda.mem_get_info()[0]>MAX_GPU_BYTES+512*2**20
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()==CANDIDATE_SHA
        spec=importlib.util.spec_from_file_location('private_online_prefill',CANDIDATE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        candidate=module.create_candidate(torch,triton)
        report.update(UUID=args.expected_uuid,SM=list(sm),device=prop.name,torch_version=torch.__version__,triton_version=triton.__version__)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for case in CASES:
                deadline();row=dict(case,passed=False);report['cases'].append(row);report['stage']=case['name'];publish()
                B,Q,K=case['B'],case['Q'],case['K'];gen=torch.Generator(device='cpu').manual_seed(case['seed'])
                values=[torch.randn(shape,generator=gen).to(torch.bfloat16).permute(0,2,1,3)
                    for shape in ((B,Q,32,512),(B,K,4,512),(B,K,4,512))]
                mask=torch.tensor(mask_values(case),dtype=torch.bool)
                ref,lref=reference(values,mask,torch.float32)
                row['fixture_sha256']=[hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for x in [*values,mask]]
                if not report.get('reference_sanity'):
                    high,_=reference(values,mask,torch.float64);sanity=errors(ref,high)
                    report['reference_sanity']=dict(passed=sanity['finite'] and sanity['relative_L2']<=TOLS['FP32_reference_relative_L2_against_FP64'],errors=sanity,scope='CPUverification FP64only; no GPUFP64')
                    assert report['reference_sanity']['passed'];del high
                q,k,v=[x.to('cuda',memory_format=torch.preserve_format) for x in values];m=mask.to('cuda')
                y,lse=candidate(q,k,v,m);torch.cuda.synchronize();deadline()
                row.update(candidate_errors=errors(y,ref),LSE_errors=lse_errors(lse,lref),compiler_resources=candidate.last_resources,
                    layout=candidate.last_layout,mask_shape=list(m.shape),mask_stride=list(m.stride()))
                empty=~mask.expand(B,32,Q,K).any(-1)
                row['all_masked_output_exact_zero']=bool((y.cpu()[empty]==0).all())
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    native=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(8,1),v.repeat_interleave(8,1),
                        attn_mask=m,is_causal=False,scale=1.,dropout_p=0.,enable_gqa=False)
                torch.cuda.synchronize();row['native_errors']=errors(native,ref)
                row['passed']=accurate(row['candidate_errors']) and accurate(row['native_errors']) and row['LSE_errors']['passed'] and row['all_masked_output_exact_zero']
                if case['name']=='causal_tail97':
                    again,again_lse=candidate(q,k,v,m);torch.cuda.synchronize()
                    repeated=errors(again,ref);again_LSE=lse_errors(again_lse,lref)
                    report['repeat']=dict(passed=accurate(repeated) and again_LSE['passed'],errors=repeated,LSE_errors=again_LSE,
                        exact_equal=bool(torch.equal(y,again)),scope='Repeatability diagnostic separate from numerical limits');del again,again_lse
                publish();assert row['passed'],'Declared FW/LSE/error-tail limits'
                assert torch.cuda.max_memory_allocated()<=MAX_GPU_BYTES,'2GiB short operation limit'
                del values,mask,ref,lref,q,k,v,m,y,lse,native;torch.cuda.empty_cache()
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-began,maximum_Torch_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
            maximum_Torch_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None)
        report['passed']=qualify_result(report);publish()
    print(json.dumps(dict(passed=report['passed'],result=str(args.output/'result.json'))));return 0 if report['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    parser.add_argument('--expected-uuid');parser.add_argument('--expected-sm',choices=['8.9','12.0']);args=parser.parse_args()
    if args.run:
        assert args.output is not None and args.expected_uuid and args.expected_sm
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
