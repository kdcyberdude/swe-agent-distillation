"""Capture one selected actual decode call without replacing its returned output."""
import hashlib
import json
import os
from pathlib import Path
from enum import Enum

INPUT_BYTE_LIMIT = 4*2**30


def scalar(value):
    if isinstance(value,Enum):
        return dict(enum_type=type(value).__module__+'.'+type(value).__qualname__,
                    name=value.name,value=scalar(value.value))
    if value is None or type(value) in (bool,int,float,str):
        return value
    if isinstance(value,(tuple,list)):
        return [scalar(item) for item in value]
    raise ValueError('Unsupported actual attention scalar metadata: '+str(type(value)))


def record(kwargs,native,candidate,directory):
    import torch
    from safetensors.torch import save_file
    from inference_adk_qat_decode_probe import graph_call
    q,k,v=kwargs['q'],kwargs['k'],kwargs['v']
    assert tuple(q.shape[-2:])==(8,512) and tuple(k.shape[-3:])==(16,1,512)
    assert k.shape==v.shape and all(x.dtype==torch.bfloat16 for x in (q,k,v))
    assert kwargs['max_seqlen_q']==3 and tuple(kwargs['window_size'])==(-1,-1)
    assert kwargs['causal'] and len(kwargs['seqused_k'])==120
    assert all(kwargs.get(name) is None for name in ('q_descale','k_descale','v_descale','alibi_slopes','sinks'))
    tensors={name:value for name,value in kwargs.items() if isinstance(value,torch.Tensor)
             and not name.startswith('softmax_segm_')}
    assert sum(x.numel()*x.element_size() for x in tensors.values())<=INPUT_BYTE_LIMIT
    metadata={name:scalar(value) for name,value in kwargs.items() if not isinstance(value,torch.Tensor)}
    directory.mkdir(parents=True,exist_ok=False)
    initial=dict(scalars=metadata,source_tensor_layouts={name:dict(shape=list(x.shape),
        stride=list(x.stride()),storage_offset=x.storage_offset(),dtype=str(x.dtype))
        for name,x in tensors.items()},GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],
        diagnostic_only=True,MFU_or_quality_qualified=False)
    (directory/'capture_started.json').write_text(json.dumps(initial,indent=2)+'\n')
    files={}
    def save(name,value):
        assert value.dtype in (torch.bfloat16,torch.int32,torch.int64,torch.float32)
        cpu=value.detach().to(device='cpu',copy=True).contiguous()
        path=directory/(name+'.safetensors')
        save_file({'value':cpu},path)
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        files[path.name]=dict(bytes=path.stat().st_size,sha256=digest,shape=list(cpu.shape),dtype=str(cpu.dtype))
    # Save operands before any replay so a later replay failure retains the input.
    for name,value in tensors.items():save(name,value)
    cu=kwargs['cu_seqlens_q'].cpu();lengths=kwargs['seqused_k'].cpu()
    assert len(cu)==121 and int(cu[0])==0 and int(cu[-1])==len(q)
    counts=(cu[1:]-cu[:-1]).tolist()
    assert all(0<=count<=3 for count in counts)
    assert all(0<counts[index]<=3 and counts[index]<=int(lengths[index])<=32768
               for index in (0,39,79,119))
    words={}
    for name,function in (('native',native),('query3',candidate)):
        output=torch.empty_like(kwargs['out'])
        arguments=dict(kwargs,out=output)
        def call(function=function,arguments=arguments,output=output):
            function(**arguments)
            return output
        eager=call().detach().cpu().contiguous()
        assert bool(torch.isfinite(eager).all())
        save(name+'_eager',eager)
        replay=graph_call(call)
        graphed=replay().detach().cpu().contiguous()
        assert bool(torch.isfinite(graphed).all())
        words[name]=torch.equal(eager.view(torch.int16),graphed.view(torch.int16))
        save(name+'_graph',graphed)
        assert words[name],name+' own graph/eager words differ'
        if name=='query3':
            assert torch.equal(eager.view(torch.int16),kwargs['out'].detach().cpu().contiguous().view(torch.int16))
    result=dict(initial,files=files,query_counts=counts,own_graph_eager_words=words,
        all_full_outputs_finite=True,actual_live_candidate_output_words_equal=True,
        captured_contexts=120,sampled_context_indices=[0,39,79,119],
        capture_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One actual selected q3 call. Native and qualified q3 helpers receive identical live '
              'operands, with distinct diagnostic output buffers. Actual candidate output is preserved. '
              'Unused physical cache slots are retained bytes, not valid KV. No serving timing or quality claim.')
    (directory/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')


def wrap(candidate,native):
    captured=False
    def forward(**kwargs):
        nonlocal captured
        result=candidate(**kwargs)
        if (not captured and kwargs.get('max_seqlen_q')==3
                and tuple(kwargs.get('window_size',()))==(-1,-1)
                and len(kwargs['seqused_k'])==120):
            # A failed first capture propagates; never substitute a later call.
            captured=True
            record(kwargs,native,candidate,Path(os.environ['VLLM_Q3_ACTUAL_CAPTURE']))
        return result
    return forward
