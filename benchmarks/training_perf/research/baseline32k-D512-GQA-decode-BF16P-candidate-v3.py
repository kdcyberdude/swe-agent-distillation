"""Default-off inference-only grouped-KV D512 operation; no import-time framework use."""
import argparse, hashlib, json, math, os, pathlib, time, traceback

LIMITS={'consumer_seconds':120,'GPU_allocated_bytes':2*2**30,'output_bytes':32*2**20}
TOLS={'forward_relative_L2':.01,'maximum_absolute_error_over_reference_RMS':.25,
      'FP32_reference_relative_L2_against_FP64':1e-5}
CORE_SHA='373eebe68a4c1f6959c81ae6c382b65c5c2893d53274a205f5ff9bbb100fb31b'
NVIDIA_SHA='d012f2a7e705592e590630a0df58099ceeb9ef71517c561fc81644c0c9399658'
KERNEL_SOURCE=r'''
import triton
import triton.language as tl

@triton.jit
def _partial(Q,K,V,M,PO,PM,PL,N:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,
 QS0:tl.constexpr,QS1:tl.constexpr,KS0:tl.constexpr,KS1:tl.constexpr,KS2:tl.constexpr,
 MS0:tl.constexpr,MS1:tl.constexpr,MS3:tl.constexpr,SPLITS:tl.constexpr,
 CHUNK:tl.constexpr,OFFSET:tl.constexpr,START:tl.constexpr,END:tl.constexpr,
 BN:tl.constexpr=16,D:tl.constexpr=512):
    group=tl.program_id(0);batch=tl.program_id(1);part=tl.program_id(2)
    r=tl.arange(0,16);d=tl.arange(0,D);col=tl.arange(0,BN)
    heads=group*8+r
    q=tl.load(Q+batch*QS0+heads[:,None]*QS1+d[None,:],r[:,None]<8,other=0)
    maximum=tl.full((16,),float('-inf'),tl.float32)
    denominator=tl.zeros((16,),tl.float32)
    output=tl.zeros((16,D),tl.float32)
    for block in range(tl.cdiv(CHUNK,BN)):
        n=part*CHUNK+block*BN+col
        in_split=(n<N)&(n<(part+1)*CHUNK)
        # One grouped KV tile load, reused for the eight actual query heads.
        k=tl.load(K+batch*KS0+group*KS1+n[:,None]*KS2+d[None,:],in_split[:,None],other=0)
        v=tl.load(V+batch*KS0+group*KS1+n[:,None]*KS2+d[None,:],in_split[:,None],other=0)
        allow=tl.load(M+batch*MS0+heads[:,None]*MS1+n[None,:]*MS3,
                      (r[:,None]<8)&in_split[None,:],other=0)
        allow=allow&(n[None,:]>=START)&(n[None,:]<END)&(n[None,:]<=OFFSET)&(r[:,None]<8)
        scores=tl.dot(q,tl.trans(k),out_dtype=tl.float32)
        scores=tl.where(allow,scores,float('-inf'))
        next_max=tl.maximum(maximum,tl.max(scores,1))
        # Empty/masked split tiles use finite exponent bases and contribute zero.
        safe_max=tl.where(next_max==float('-inf'),0.,next_max)
        alpha=tl.where(maximum==float('-inf'),0.,tl.exp(maximum-safe_max))
        probabilities=tl.where(allow,tl.exp(scores-safe_max[:,None]),0.)
        denominator=denominator*alpha+tl.sum(probabilities,1)
        # BF16 probabilities and native BF16 V; tensor-core FP32 accumulation.
        output=output*alpha[:,None]+tl.dot(probabilities.to(tl.bfloat16),v,out_dtype=tl.float32)
        maximum=next_max
    base=((batch*HQ+heads)*SPLITS+part)
    tl.store(PM+base,maximum,r<8);tl.store(PL+base,denominator,r<8)
    tl.store(PO+base[:,None]*D+d[None,:],output,r[:,None]<8)

@triton.jit
def _merge(PO,PM,PL,Y,HQ:tl.constexpr,SPLITS:tl.constexpr,D:tl.constexpr=512):
    head=tl.program_id(0)//8;tile=tl.program_id(0)%8;batch=tl.program_id(1)
    parts=tl.arange(0,SPLITS);d=tile*64+tl.arange(0,64)
    base=(batch*HQ+head)*SPLITS+parts
    maximum=tl.load(PM+base);denominator=tl.load(PL+base)
    global_max=tl.max(maximum,0);safe_max=tl.where(global_max==float('-inf'),0.,global_max)
    weight=tl.where(denominator>0,tl.exp(maximum-safe_max),0.)
    total=tl.sum(weight*denominator,0)
    partial=tl.load(PO+base[:,None]*D+d[None,:])
    numerator=tl.sum(partial*weight[:,None],0)
    result=tl.where(total>0,numerator/tl.maximum(total,1.e-30),0.)
    tl.store(Y+(batch*HQ+head)*D+d,result)
'''

def validate_geometry(shape,kv_shape,offset,start,end,training,requires_grad):
    B,H,Q,D=shape;BK,HK,N,DK=kv_shape
    assert (B in (1,2) and H in (8,32) and Q==1 and D==512)
    assert BK==B and HK==H//8 and DK==512 and 1<=N<=32768
    assert type(offset) is int and 0<=offset<=32767
    assert 0<=start<end<=N and start<=min(offset,end-1)
    assert training is False and not any(requires_grad)
    return B,H,HK,N

def validate_KV_layout(shape,strides,storage_offset,storage_elements):
    """Two source-backed dense cache families; no arbitrary as_strided support."""
    B,HK,N,D=shape
    assert B in (1,2) and HK in (1,4) and D==512 and N>=1
    assert len(strides)==4 and all(type(s) is int and s>0 for s in strides)
    s0,s1,s2,s3=strides
    assert s3==1 and type(storage_offset) is int and storage_offset>=0
    assert type(storage_elements) is int and storage_elements>0
    if s2==D and s1%D==0 and s1>=N*D and s0==HK*s1:
        layout='BHND';capacity=s1//D
    elif s1==D and s2==HK*D and s0%(HK*D)==0 and s0>=N*HK*D:
        layout='token_major';capacity=s0//(HK*D)
    else:raise AssertionError('Unsupported/broadcast/overlapping KV strides')
    assert capacity>=N
    last=storage_offset+(B-1)*s0+(HK-1)*s1+(N-1)*s2+(D-1)
    assert last<storage_elements, 'KV logical view exceeds backing storage'
    return {'layout':layout,'logical_N':N,'capacity_from_strides':capacity,
            'stride':list(strides),'storage_offset':storage_offset,'last_element_index':last,
            'backing_storage_elements':storage_elements,'nonoverlap':True}

def create_candidate(torch,triton):
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    core=pathlib.Path(tl.__file__).with_name('core.py')
    backend=pathlib.Path(triton.__file__).parent/'backends/nvidia/compiler.py'
    assert hashlib.sha256(core.read_bytes()).hexdigest()==CORE_SHA
    assert hashlib.sha256(backend.read_bytes()).hexdigest()==NVIDIA_SHA
    scope={'__name__':'private_D512_GQA_v1','__builtins__':__builtins__}
    # JIT's inspect.getsource requires a real source file; compile the OWN file's
    # embedded text with a linecache registration rather than touching packages.
    import linecache
    filename=str(pathlib.Path(__file__).resolve())+'::<grouped_kernel>'
    linecache.cache[filename]=(len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),filename)
    exec(compile(KERNEL_SOURCE,filename,'exec'),scope)
    def candidate(q,k,v,mask,*,query_offset,valid_start,valid_end,training=False):
        B,H,HK,N=validate_geometry(tuple(q.shape),tuple(k.shape),query_offset,valid_start,valid_end,
                                  training,(q.requires_grad,k.requires_grad,v.requires_grad))
        assert torch.is_grad_enabled() is False
        assert tuple(v.shape)==tuple(k.shape) and q.dtype==k.dtype==v.dtype==torch.bfloat16
        assert q.is_cuda and q.device==k.device==v.device==mask.device
        assert tuple(torch.cuda.get_device_capability(q.device)) in ((8,9),(12,0))
        assert k.stride()==v.stride()
        candidate.last_layout=[validate_KV_layout(tuple(t.shape),tuple(t.stride()),t.storage_offset(),
          t.untyped_storage().nbytes()//t.element_size()) for t in (k,v)]
        assert q.stride(0)==H*512 and q.stride(1)==512 and q.stride(-1)==1
        assert mask.dtype==torch.bool and mask.ndim==4 and mask.shape[0]==B and mask.shape[2:]==(1,N)
        assert mask.shape[1] in (1,H) and mask.stride(-1)==1
        # 256 independent KV partitions across B*KVgroups on both architectures.
        # Merge tiles D64 to bound its split*D register block, rather than spills.
        splits=1 if N<=512 else 256//(B*HK)
        chunk=math.ceil(N/splits)
        partial=torch.empty((B,H,splits,512),device=q.device,dtype=torch.float32)
        pm=torch.empty((B,H,splits),device=q.device,dtype=torch.float32)
        pl=torch.empty_like(pm);out=torch.empty((B,H,1,512),device=q.device,dtype=q.dtype)
        mh=0 if mask.shape[1]==1 else mask.stride(1)
        partial_kernel=scope['_partial'][(HK,B,splits)](q,k,v,mask,partial,pm,pl,N,H,HK,
          q.stride(0),q.stride(1),k.stride(0),k.stride(1),k.stride(2),mask.stride(0),mh,mask.stride(3),
          splits,chunk,query_offset,valid_start,valid_end,num_warps=8,num_stages=1)
        merge_kernel=scope['_merge'][(H*8,B)](partial,pm,pl,out,H,splits,num_warps=8,num_stages=1)
        candidate.last_resources=[{'kernel':name,'shared_bytes':compiled.metadata.shared,
          'registers_per_thread':getattr(compiled,'n_regs',None),'spill_count':getattr(compiled,'n_spills',None)}
          for name,compiled in (('partial',partial_kernel),('merge',merge_kernel))]
        assert all(x['shared_bytes']<=99*1024 for x in candidate.last_resources), 'SM89 shared-memory budget'
        return out
    return candidate,scope

def run(args):
    import torch,triton
    from torch.nn.attention import SDPBackend,sdpa_kernel
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report={'schema':1,'closed':False,'passed':False,'cases':[],'tolerances':TOLS,
      'scope':'Inference operation only. No GRPO cycle, MFU, model quality, P2P wire or measured HBM utilization.',
      'implementation':'group8 heads, unreplicated KV, stableFP32 online/split merge, BF16 probability*BF16 V with FP32 dot accumulator'}
    def publish():
        raw=json.dumps(report,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<LIMITS['output_bytes']
        temp=args.output/'result.tmp';temp.write_text(raw);os.replace(temp,args.output/'result.json')
    def deadline():assert time.monotonic()-began<LIMITS['consumer_seconds']
    def metrics(y,ref):
        y=y.detach().cpu().double();ref=ref.double();delta=(y-ref).abs();rms=ref.square().mean().sqrt().item()
        scaled=delta.flatten()/max(rms,1e-30)
        return {'finite':bool(torch.isfinite(y).all()),'relative_L2':(y-ref).norm().item()/max(ref.norm().item(),1e-30),
          'maximum_absolute_over_reference_RMS':scaled.max().item(),
          'normalized_error_quantiles':torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=torch.float64)).tolist()}
    def passed(m):return m['finite'] and m['relative_L2']<=.01 and m['maximum_absolute_over_reference_RMS']<=.25
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']==args.expected_uuid and torch.cuda.device_count()==1
        props=torch.cuda.get_device_properties(0);sm=tuple(int(x) for x in args.expected_sm.split('.'))
        assert (props.major,props.minor)==sm and sm in ((8,9),(12,0))
        assert str(props.uuid).removeprefix('GPU-').lower()==args.expected_uuid.removeprefix('GPU-').lower()
        assert torch.cuda.mem_get_info()[0]>LIMITS['GPU_allocated_bytes']+512*2**20
        report.update(device=props.name,SM=list(sm),torch_version=torch.__version__,triton_version=triton.__version__)
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
        candidate,kernels=create_candidate(torch,triton)
        specs=[(1,8,129,128,0,129),(1,32,129,128,0,129),(2,8,129,127,4,128),
               (2,32,129,127,4,128),(1,8,32768,32767,0,32768),(1,32,32768,32767,0,32768),
               (1,8,129,128,0,129),(1,32,129,128,0,129),(2,8,129,127,4,128),(2,32,129,127,4,128)]
        with torch.inference_mode():
            for i,(B,H,N,offset,start,end) in enumerate(specs):
                deadline();HK=H//8;fixture_index=i if i<6 else i-6
                gen=torch.Generator(device='cpu').manual_seed(20261012 if fixture_index==1 else 20261012+100+fixture_index)
                cpu=[torch.randn(shape,generator=gen).to(torch.bfloat16).permute(0,2,1,3)
                     for shape in ((B,1,H,512),(B,N,HK,512),(B,N,HK,512))]
                allowed=(torch.arange(N)>=start)&(torch.arange(N)<end)&(torch.arange(N)<=offset)
                mask=allowed[None,None,None,:].expand(B,1,1,N).to('cuda')
                q,k,v=[x.to('cuda',memory_format=torch.preserve_format) for x in cpu]
                if i>=6:
                    # Same represented values; only independently allocated cache layout changes.
                    layout='token_major' if i==9 else 'BHND';capacity=257 if i>=8 else N
                    def cache_view(source):
                        backing=torch.empty((B,capacity,HK,512) if layout=='token_major' else (B,HK,capacity,512),
                          dtype=source.dtype,device=source.device)
                        view=backing[:,:N].permute(0,2,1,3) if layout=='token_major' else backing[:,:,:N]
                        view.copy_(source);return view
                    k,v=cache_view(k),cache_view(v)
                row={'B':B,'Hq':H,'Hkv':HK,'N':N,'offset':offset,'valid_range':[start,end],'passed':False};report['cases'].append(row)
                # Unreplicated grouped FP32 reference, never GPU learner offload.
                def reference(dtype):
                    qf,kf,vf=[x.to(dtype) for x in cpu]
                    scores=torch.einsum('bhgd,bhnd->bhgn',qf.reshape(B,HK,8,512),kf)
                    p=scores.masked_fill(~allowed[None,None,None,:],float('-inf')).softmax(-1)
                    return torch.einsum('bhgn,bhnd->bhgd',p,vf).reshape(B,H,1,512)
                ref=reference(torch.float32)
                if i==0:
                    sanity=metrics(ref,reference(torch.float64));assert sanity['relative_L2']<=1e-5
                    report['FP32_reference_sanity']=sanity
                torch.cuda.reset_peak_memory_stats();deadline()
                y=candidate(q,k,v,mask,query_offset=offset,valid_start=start,valid_end=end)
                torch.cuda.synchronize();errors=metrics(y,ref);row['candidate_errors']=errors
                assert passed(errors), 'candidate numerical limits'
                again=candidate(q,k,v,mask,query_offset=offset,valid_start=start,valid_end=end)
                torch.cuda.synchronize();repeat=metrics(again,ref);row['repeat_errors']=repeat;assert passed(repeat)
                # Long large control is group-streamed to obey 2GiB, distinctly labelled.
                controls=[]
                group_streamed=H==32 and N==32768
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    for group in range(HK if group_streamed else 1):
                        cq=q[:,group*8:(group+1)*8] if group_streamed else q
                        ck=k[:,group:group+1] if group_streamed else k
                        cv=v[:,group:group+1] if group_streamed else v
                        rk=ck.repeat_interleave(8,1);rv=cv.repeat_interleave(8,1)
                        control=torch.nn.functional.scaled_dot_product_attention(cq,rk,rv,attn_mask=mask,
                          is_causal=False,dropout_p=0.,scale=1.,enable_gqa=False)
                        controls.append(control);del rk,rv
                native=torch.cat(controls,1) if group_streamed else controls[0]
                native_errors=metrics(native,ref);row['native_errors']=native_errors;assert passed(native_errors)
                # Warm operation wall+CUDA-event timing includes allocation/repeat and
                # launches, excludes initial compilation, reference and output copies.
                def native_call():
                    outs=[]
                    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                        assert not torch.backends.cuda.math_sdp_enabled()
                        for group in range(HK if group_streamed else 1):
                            cq=q[:,group*8:(group+1)*8] if group_streamed else q
                            ck=k[:,group:group+1] if group_streamed else k
                            cv=v[:,group:group+1] if group_streamed else v
                            outs.append(torch.nn.functional.scaled_dot_product_attention(cq,
                              ck.repeat_interleave(8,1),cv.repeat_interleave(8,1),attn_mask=mask,
                              is_causal=False,dropout_p=0.,scale=1.,enable_gqa=False))
                    return torch.cat(outs,1) if group_streamed else outs[0]
                def measure(fn):
                    samples=[];wall=[]
                    for _ in range(5):
                        deadline();torch.cuda.synchronize();begin=torch.cuda.Event(enable_timing=True);finish=torch.cuda.Event(enable_timing=True)
                        t=time.monotonic();begin.record();out=fn();finish.record();finish.synchronize()
                        samples.append(begin.elapsed_time(finish));wall.append((time.monotonic()-t)*1000);del out
                    return {'CUDA_event_ms':samples,'synchronized_host_ms':wall,'scope':'warm operation inclallocations/repetition+merge; excludescompile/reference/copies'}
                timings={'candidate':measure(lambda:candidate(q,k,v,mask,query_offset=offset,valid_start=start,valid_end=end)),
                         'native':measure(native_call),'comparable_invocation':not group_streamed}
                row.update(candidate_errors=errors,repeat_errors=repeat,native_errors=native_errors,
                  timings=timings,compiler_resources=candidate.last_resources,KV_layout=candidate.last_layout,
                  exact_candidate_repeat=bool(torch.equal(y,again)),native_control_invocations=HK if group_streamed else 1,
                  native_control_scope='four group-streamed calls; no direct whole-invocation speedup claim' if group_streamed else 'all query heads one call inclrepeatKV',
                  candidate_KV_payload_bytes=k.numel()*k.element_size()+v.numel()*v.element_size(),
                  native_logical_repeat_payload_bytes=8*(k.numel()*k.element_size()+v.numel()*v.element_size()),passed=True)
                assert torch.cuda.max_memory_allocated()<=LIMITS['GPU_allocated_bytes']
                deadline();del q,k,v,y,again,native,controls,mask,ref,cpu;torch.cuda.empty_cache();publish()
        report['passed']=len(report['cases'])==10 and all(x['passed'] for x in report['cases'])
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-began,source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
          max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
          compiler_resource_metadata=[{'name':name,'shared_bytes':getattr(getattr(value,'metadata',None),'shared',None)}
             for name,value in kernels.items() if name in ('_partial','_merge')] if 'kernels' in locals() else [])
        publish()
    return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--expected-uuid')
    parser.add_argument('--expected-sm',choices=['8.9','12.0']);parser.add_argument('--output',type=pathlib.Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_operations":0}')
    else:
        assert args.expected_uuid and args.expected_sm and args.output
        raise SystemExit(run(args))
