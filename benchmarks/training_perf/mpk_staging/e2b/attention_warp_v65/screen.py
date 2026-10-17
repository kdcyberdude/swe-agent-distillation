"""Actual represented attention comparison; imports CUDA only after admission."""
import hashlib
import json
from pathlib import Path
import statistics

UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def reference(case):
    import torch
    q=case['query'].double();k=case['keys'].double();v=case['values'].double()
    return torch.softmax((q@k.T)*case['native_contract']['scale'],dim=-1)@v


def compare(output,expected):
    import torch
    if output.dtype!=torch.bfloat16 or output.shape!=expected.shape:raise ValueError('Original BF16 attention output required')
    error=output.double()-expected
    rms=expected.square().mean().sqrt()
    relative=(error.norm()/expected.norm()).item()
    normalized=error.abs()/rms
    maximum=normalized.max().item()
    finite=bool(torch.isfinite(output).all() and torch.isfinite(expected).all())
    index=int(normalized.argmax())
    return dict(passed=finite and relative<=.01 and maximum<=.1,finite=finite,
        relative_l2=relative,max_error_over_reference_rms=maximum,
        error_over_rms_quantiles=torch.quantile(normalized.flatten(),torch.tensor([.5,.9,.99,1.],dtype=torch.float64)).tolist(),
        significant_outliers=int((normalized>.1).sum()),worst_flat_index=index,
        worst_candidate_value=output.flatten()[index].item(),worst_reference_value=expected.flatten()[index].item())


def validate_cases(cases):
    import torch
    if set(cases)!={'0','4','15'}:raise ValueError('Local/global/shared actual cases required')
    for layer,case in cases.items():
        d=512 if layer=='4' else 256
        owner={'0':0,'4':4,'15':13}[layer]
        window=0 if d==512 else 512
        p=case['position'];start=max(0,p-window+1) if window else 0
        if (case['head_dim'],case['owner'],case['window'],case['valid_start'],case['valid_stop'])!=(d,owner,window,start,p+1):raise ValueError('Actual attention cache validity differs')
        if not 0<=p<32768:raise ValueError('Original32K position bound required')
        for name,shape in dict(query=(8,d),keys=(p+1-start,d),values=(p+1-start,d),control_output=(8,d)).items():
            x=case[name]
            if x.device.type!='cpu' or x.dtype!=torch.bfloat16 or tuple(x.shape)!=shape or not x.is_contiguous() or not torch.isfinite(x).all():raise ValueError('Actual finite represented BF16 fixture required')
        contract=case['native_contract']
        if contract['backend']!='vllm.v1.attention.backends.triton_attn' or contract['scale']!=1. or contract['softcap']!=0. or contract['kv_quant_mode']!='NONE' or contract['chunk_lookback']!=-1 or contract['use_alibi_sqrt'] or contract['use_td']:raise ValueError('Original native BF16 text attention settings required')
        if contract['window']!=([-1,-1] if window==0 else [511,0]):raise ValueError('Original causal native window required')
    return cases


def worker(spec):
    import os
    if os.environ.get('ADK_MPK_ADMITTED')!=spec['label'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:raise PermissionError('Only primary exact GPU admission')
    import torch
    from torch.utils.cpp_extension import load_inline
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    props=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or 'GPU-'+str(props.uuid).removeprefix('GPU-')!=UUID or (props.major,props.minor)!=(12,0):raise ValueError('Original GPU1 required')
    cases=validate_cases(torch.load(spec['payload'],map_location='cpu',weights_only=True))
    out=Path(spec['output'])/'screen';out.mkdir(exist_ok=False)
    build=out/'build';build.mkdir()
    source=Path(spec['bundle'])
    module=load_inline(name='e2b_attention_same_tree_v65',
        cpp_sources='void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);',
        cuda_sources=(source/'probe.cu').read_text(),functions=['run'],
        extra_include_paths=[str(source),str(Path(spec['runtime_source'])/'include/mirage/persistent_kernel')],
        extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-lineinfo'],
        build_directory=str(build),verbose=True)
    reports={};saved={}
    for layer,case in cases.items():
        d=case['head_dim'];p=case['position'];start=case['valid_start']
        q=case['query'].cuda();k=torch.zeros((32768,d),dtype=torch.bfloat16,device='cuda');v=torch.zeros_like(k)
        k[start:p+1].copy_(case['keys']);v[start:p+1].copy_(case['values'])
        position=torch.tensor([p],dtype=torch.int64,device='cuda')
        actual=[torch.full_like(q,float('nan')) for _ in range(2)]
        for opt in (0,1):module.run(q,k,v,position,actual[opt],opt)
        # Same original Triton implementation and interleaved BF16 K/V strides.
        block=spec['native_block_sizes'][layer];blocks=(p+block)//block
        cache=torch.zeros((blocks,block,1,2,d),dtype=torch.bfloat16,device='cuda')
        nk,nv=cache.unbind(3)
        cache.view(-1,2,d)[:p+1,0,:].copy_(k[:p+1])
        cache.view(-1,2,d)[:p+1,1,:].copy_(v[:p+1])
        native=torch.full((1,8,d),float('nan'),dtype=torch.bfloat16,device='cuda')
        contract=case['native_contract']
        unified_attention(q=q.view(1,8,d),k=nk,v=nv,out=native,
            cu_seqlens_q=torch.tensor([0,1],dtype=torch.int32,device='cuda'),max_seqlen_q=1,
            seqused_k=torch.tensor([p+1],dtype=torch.int32,device='cuda'),max_seqlen_k=p+1,
            softmax_scale=contract['scale'],causal=True,window_size=tuple(contract['window']),
            block_table=torch.arange(blocks,dtype=torch.int32,device='cuda').view(1,blocks),
            softcap=contract['softcap'],q_descale=None,k_descale=None,v_descale=None,
            chunk_lookback=contract['chunk_lookback'],use_td=contract['use_td'],
            mm_prefix_clamp_sliding_window=contract['mm_prefix_clamp_sliding_window'])
        torch.cuda.synchronize()
        outputs=dict(control=actual[0].cpu(),candidate=actual[1].cpu(),native_2D=native.reshape(8,d).cpu())
        expected=reference(case)
        metrics={name:compare(value,expected) for name,value in outputs.items()}
        control_equal=torch.equal(outputs['control'].view(torch.int16),case['control_output'].view(torch.int16))
        candidate_equal=torch.equal(outputs['candidate'].view(torch.int16),outputs['control'].view(torch.int16))
        passed=control_equal and candidate_equal and all(x['passed'] for x in metrics.values())
        report=dict(passed=passed,position=p,head_dim=d,control_exact_actual_capture=control_equal,
            candidate_exact_control=candidate_equal,FP64=metrics)
        if passed:
            times={}
            for opt in (0,1):
                for _ in range(3):module.run(q,k,v,position,actual[opt],opt)
                batches=[]
                for _ in range(5):
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(16):module.run(q,k,v,position,actual[opt],opt)
                    b.record();b.synchronize();batches.append(a.elapsed_time(b)/16)
                times[str(opt)]=dict(milliseconds_per_call=batches,median_ms=statistics.median(batches))
            report.update(short_event_screen=times,control_over_candidate=times['0']['median_ms']/times['1']['median_ms'])
        reports[layer]=report;saved[layer]=outputs
        write(out/'partial.json',dict(cases=reports,full_model=False,speed_qualified=False))
    torch.save(saved,out/'actual_outputs.pt')
    passed=all(case['passed'] for case in reports.values())
    write(out/'completion.json',dict(passed=passed,cases=reports,limits=dict(relative_l2=.01,max_error_over_reference_rms=.1),
        candidate_exact_control_required=True,native_control='Pinned original vLLM unified Triton2D operation; no production3D timing claim',
        full_model=False,full_quality=False,speed_qualified=False,final600s_pair=False))
    if not passed:raise ValueError('Actual capture/control/native/FP64 attention check failed')
