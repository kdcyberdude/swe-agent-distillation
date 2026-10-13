"""Default-off exact witnessed B2 D512 shape: synthetic-mask FW allocation/selected-row agreement only."""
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
MAX_GPU_BYTES=10*2**30
MAX_OUTPUT_BYTES=32*2**20
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
CANDIDATE=Path('/input/online-prefill.py')
CANDIDATE_SHA='0f23d90ec4bafa6000de1fd72172b09b50e05bbf6e2e3a430628e996777d917e'
SHORT_WORKER=Path('/input/short-worker.py')
SHORT_WORKER_SHA='a396d85bfb995aa71e9c201fb8248099b99c02bb7e716dbd4af77c338f8326af'
SHORT_BASIS=Path('/input/short-qualification.json')
B,H,HK,Q,K,D=2,32,4,31488,32511,512
QUERY_ROWS=[0,15,16,511,1023,16384,31487]
TOLS=dict(selected_FW_relative_L2=.01,maximum_absolute_error_over_reference_RMS=.25,
    LSE_absolute_error=.005,oracle_FP32_relative_L2_against_CPU_FP64=1e-4,
    oracle_maximum_error_over_CPU_FP64_RMS=.001)


def load_pinned(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,str(path)
    spec=importlib.util.spec_from_file_location(path.stem.replace('-','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def synthetic_allowed(batch,query,key):
    # Declared synthetic contents ONLY; actual native StaticCache occupancy unknown.
    offset=0 if batch==0 else 31;end=Q if batch==0 else Q+31
    return key<end and key<=query+offset and not(batch==1 and key==40)


def qualify_result(r):
    e=r.get('selected_errors',{})
    return (r.get('closed') is True and 'error' not in r and r.get('short_basis_passed') is True
        and r.get('oracle_sanity',{}).get('passed') is True and r.get('full_output_finite') is True
        and r.get('full_LSE_finite') is True and r.get('shape')==[B,H,Q,D]
        and e.get('finite') is True and e['relative_L2']<=TOLS['selected_FW_relative_L2']
        and e['normalized_quantiles'][-1]<=TOLS['maximum_absolute_error_over_reference_RMS']
        and r.get('selected_LSE_maximum_error',float('inf'))<=TOLS['LSE_absolute_error']
        and r.get('maximum_Torch_allocated_bytes',MAX_GPU_BYTES+1)<=MAX_GPU_BYTES)


def reference_selected(torch,q,k,v,mask,rows):
    # FP32 grouped oracle with score storage only for selected query rows.
    # No full QxK scores, KVrepeat8, GPUFP64 or bulk CPU payload copies.
    batch,heads,_,dims=q.shape;keys=k.shape[2]
    indices=torch.tensor(rows,device=q.device,dtype=torch.int64)
    out=torch.empty((batch,heads,len(rows),dims),device=q.device,dtype=torch.float32)
    lse=torch.empty((batch,heads,len(rows)),device=q.device,dtype=torch.float32)
    for b in range(batch):
        allowed=mask[b,0].index_select(0,indices)
        for group in range(4):
            qf=q[b,group*8:(group+1)*8].index_select(1,indices).float()
            scores=torch.empty((8,len(rows),keys),device=q.device,dtype=torch.float32)
            for start in range(0,keys,1024):
                end=min(start+1024,keys)
                scores[:,:,start:end]=qf@k[b,group,start:end].float().transpose(0,1)
            scores=scores.masked_fill(~allowed[None],float('-inf'))
            probabilities=scores.softmax(-1)
            acc=torch.zeros((8,len(rows),dims),device=q.device,dtype=torch.float32)
            for start in range(0,keys,1024):
                end=min(start+1024,keys)
                acc+=probabilities[:,:,start:end]@v[b,group,start:end].float()
            out[b,group*8:(group+1)*8]=acc
            lse[b,group*8:(group+1)*8]=torch.logsumexp(scores,dim=-1)
    return out,lse


def run(args):
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False);torch=None
    r=dict(schema='baseline32k_D512_online_GQA_prefill_long_shape_v1',closed=False,passed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),candidate_source_sha256=CANDIDATE_SHA,
        short_worker_source_sha256=SHORT_WORKER_SHA,shape=[B,H,Q,D],KV_shape=[B,HK,K,D],tolerances=TOLS,
        query_rows=QUERY_ROWS,scope='Exact witnessed shape/layout, synthetic representedBF16 fixture/boolmask; full FW finite+allocation and selectedrow FP32 agreement only, no native model/BW/sustained MFU/quality claim',
        mask_scope='Synthetic B0 causal offset0/end31488; B1 causal offset31/end31519/key40hole. Not exported native maskcontents/occupied cache extent; no inferred actual input validity.',
        reference_scope='GPUFP32/TF32False grouped score/PV oracle for seven selected rows; Ktiles<=1024; independently checked against tiny same represented CPUFP64 verification fixture',
        timing_scope='Cold fullshape dispatch wall/stream-eventspan includes initial JIT/host wait, allocation and launch; kernel-active time/isolated speed unknown',
        verification_transfers='Small oracle-sanity fixture and selected query rows only; no long QKV/mask/output CPU copy',
        backward=None,full_model_fit=None,whole_job_speedup=None,MFU=None,bandwidth=None,board_energy=None)
    def publish():
        raw=json.dumps(r,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<MAX_OUTPUT_BYTES
        temp=args.output/'result.tmp'
        with temp.open('w') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,args.output/'result.json')
    def deadline():assert time.monotonic()-began<LIMIT_SECONDS,'Bounded120s exact longshape deadline'
    def errors(y,reference):
        c=y.detach().to(device='cpu',dtype=torch.float64);ref=reference.detach().to(device='cpu',dtype=torch.float64)
        if not bool(torch.isfinite(c).all() and torch.isfinite(ref).all()):
            return dict(finite=False,relative_L2=None,normalized_quantiles=[None]*5)
        delta=c-ref;rms=ref.square().mean().sqrt().item();scaled=delta.abs().flatten()/max(rms,1e-30)
        return dict(finite=True,relative_L2=delta.norm().item()/max(ref.norm().item(),1e-30),
            normalized_quantiles=torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=scaled.dtype)).tolist())
    try:
        short=load_pinned(SHORT_WORKER,SHORT_WORKER_SHA);basis=json.loads(SHORT_BASIS.read_text())
        assert basis['source_sha256']==SHORT_WORKER_SHA and basis['candidate_source_sha256']==CANDIDATE_SHA and basis['passed'] and short.qualify_result(basis)
        r.update(short_basis_passed=True,short_basis_sha256=hashlib.sha256(SHORT_BASIS.read_bytes()).hexdigest());publish()
        import torch,triton
        assert args.expected_uuid==UUID and args.expected_sm=='12.0' and os.environ['CUDA_VISIBLE_DEVICES']==UUID
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
        prop=torch.cuda.get_device_properties(0)
        assert str(prop.uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        assert len(os.sched_getaffinity(0))==2 and torch.cuda.mem_get_info()[0]>MAX_GPU_BYTES+512*2**20
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        candidate=load_pinned(CANDIDATE,CANDIDATE_SHA).create_candidate(torch,triton)
        r.update(UUID=UUID,SM=[12,0],device=prop.name,torch_version=torch.__version__,triton_version=triton.__version__)
        with torch.no_grad():
            # Tiny oracle sanity preserves retained seed/QKV source order. This is
            # verification-only CPUFP64, not production offload or GPUFP64.
            gen=torch.Generator(device='cpu').manual_seed(20261012)
            small=[torch.randn(shape,generator=gen).to(torch.bfloat16).permute(0,2,1,3)
                for shape in ((1,1,32,512),(1,129,4,512),(1,129,4,512))]
            sq,sk,sv=[x.to('cuda') for x in small];smask=torch.ones((1,1,1,129),device='cuda',dtype=torch.bool)
            gpu_ref,_=reference_selected(torch,sq,sk,sv,smask,[0])
            cq,ck,cv=[x.double() for x in small]
            scores=torch.einsum('bhgd,bhkd->bhgk',cq.reshape(1,4,8,512),ck)
            high=torch.einsum('bhgk,bhkd->bhgd',scores.softmax(-1),cv).reshape(1,32,1,512)
            sanity=errors(gpu_ref,high);r['oracle_sanity']=dict(passed=sanity['finite'] and sanity['relative_L2']<=TOLS['oracle_FP32_relative_L2_against_CPU_FP64'] and sanity['normalized_quantiles'][-1]<=TOLS['oracle_maximum_error_over_CPU_FP64_RMS'],errors=sanity)
            assert r['oracle_sanity']['passed'];del small,sq,sk,sv,smask,gpu_ref,cq,ck,cv,scores,high
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();deadline();r['stage']='long_GPU_fixture_and_explicit_synthetic_mask';publish();setup=time.monotonic()
            gen=torch.Generator(device='cuda').manual_seed(20261013)
            q=torch.randn((B,Q,H,D),device='cuda',dtype=torch.bfloat16,generator=gen).permute(0,2,1,3)
            k=torch.randn((B,HK,K,D),device='cuda',dtype=torch.bfloat16,generator=gen)
            v=torch.randn((B,HK,K,D),device='cuda',dtype=torch.bfloat16,generator=gen)
            mask=torch.empty((B,1,Q,K),device='cuda',dtype=torch.bool)
            keys=torch.arange(K,device='cuda',dtype=torch.int32)[None,:]
            for b in range(B):
                offset=0 if b==0 else 31;end=Q if b==0 else Q+31
                for start in range(0,Q,128):
                    deadline();finish=min(start+128,Q);queries=torch.arange(start,finish,device='cuda',dtype=torch.int32)[:,None]
                    allowed=(keys<=queries+offset)&(keys<end)
                    if b==1:allowed=allowed&(keys!=40)
                    mask[b,0,start:finish].copy_(allowed)
            del keys,queries,allowed
            assert q.stride()==(515899392,512,16384,1) and k.stride()==v.stride()==(66582528,16645632,512,1)
            assert mask.stride()==(1023706368,1023706368,32511,1)
            torch.cuda.synchronize();deadline();r.update(fixture_seconds=time.monotonic()-setup,
                actual_strides=dict(query=list(q.stride()),key=list(k.stride()),value=list(v.stride()),mask=list(mask.stride())),
                source_storage_bytes=dict(query=q.untyped_storage().nbytes(),key=k.untyped_storage().nbytes(),value=v.untyped_storage().nbytes(),mask=mask.untyped_storage().nbytes()),
                KV_alias=k.data_ptr()==v.data_ptr(),baseline_allocated_bytes=torch.cuda.memory_allocated(),baseline_reserved_bytes=torch.cuda.memory_reserved())
            assert torch.cuda.max_memory_allocated()<=MAX_GPU_BYTES
            r['stage']='fullshape_online_forward';publish()
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start=time.monotonic();begin.record()
            y,lse=candidate(q,k,v,mask);end.record();torch.cuda.synchronize();deadline()
            r.update(full_dispatch_host_seconds=time.monotonic()-start,full_dispatch_stream_event_ms=begin.elapsed_time(end),
                forward_peak_allocated_bytes=torch.cuda.max_memory_allocated(),forward_peak_reserved_bytes=torch.cuda.max_memory_reserved(),compiler_resources=candidate.last_resources)
            assert r['forward_peak_allocated_bytes']<=MAX_GPU_BYTES;publish()
            r['stage']='fullfinite_and_selected_GPU_FP32_reference';publish()
            finite=True;LSEfinite=True
            for b in range(B):
                for start in range(0,Q,128):
                    deadline();finite=finite and bool(torch.isfinite(y[b,:,start:start+128]).all().item())
                    LSEfinite=LSEfinite and bool(torch.isfinite(lse[b,:,start:start+128]).all().item())
            r.update(full_output_finite=finite,full_LSE_finite=LSEfinite);assert finite and LSEfinite
            reference,Lref=reference_selected(torch,q,k,v,mask,QUERY_ROWS);torch.cuda.synchronize();deadline()
            indices=torch.tensor(QUERY_ROWS,device='cuda',dtype=torch.int64)
            selected=y.index_select(2,indices);selected_LSE=lse.index_select(2,indices)
            r['selected_errors']=errors(selected,reference)
            selected_LSE_error=(selected_LSE-Lref).abs().max().item()
            r['selected_LSE_maximum_error']=selected_LSE_error if math.isfinite(selected_LSE_error) else None
            assert r['selected_errors']['finite'] and r['selected_errors']['relative_L2']<=TOLS['selected_FW_relative_L2'] and r['selected_errors']['normalized_quantiles'][-1]<=TOLS['maximum_absolute_error_over_reference_RMS']
            assert r['selected_LSE_maximum_error'] is not None and r['selected_LSE_maximum_error']<=TOLS['LSE_absolute_error']
            r['analytical_query0_batch0_single_key_matches_value']=bool(torch.equal(y[0,:,0],v[0,:,0].repeat_interleave(8,0)))
            assert r['analytical_query0_batch0_single_key_matches_value']
    except BaseException as error:
        r.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        r.update(closed=True,seconds=time.monotonic()-began,
            maximum_Torch_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None and torch.cuda.is_initialized() else None,
            maximum_Torch_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None and torch.cuda.is_initialized() else None)
        r['passed']=qualify_result(r);publish()
    print(json.dumps(dict(passed=r['passed'],result=str(args.output/'result.json'))));return 0 if r['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    parser.add_argument('--expected-uuid');parser.add_argument('--expected-sm',choices=['12.0']);args=parser.parse_args()
    if args.run:
        assert args.output is not None and args.expected_uuid and args.expected_sm
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
