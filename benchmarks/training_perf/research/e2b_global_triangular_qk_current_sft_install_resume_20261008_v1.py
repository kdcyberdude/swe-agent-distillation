"""Exact raw-QK seam with current-input diagnostic oracle; no import-time GPU."""
import ast
import hashlib
from pathlib import Path
import weakref

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'fused_softmax.py'
SOURCE_SHA='77563689e63bc9b8f57eddf8431ab77989105e0bed64b86c0d83c929a008d9d2'


def require(ok,message):
    if not ok:raise ValueError(message)


def source():
    raw=SOURCE.read_text();require(hashlib.sha256(raw.encode()).hexdigest()==SOURCE_SHA,'Frozen current attention source changed')
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='attention')
    before=ast.get_source_segment(raw,node);old='scores = torch.matmul(query, key.transpose(2, 3))'
    new='scores = _current_QK(module, query, key, attention_mask, scaling, recompute)'
    require(before.count(old)==1,'Exactly one unpadded original raw QK seam required');after=before.replace(old,new)
    require(after.replace(new,old)==before,'Original complete attention source inverse differs')
    return before,after


def install(torch,fused,arm,output,rank):
    from e2b_global_triangular_qk_kernel_resume_20261008_v1 import triangular_qk
    from safetensors.torch import save_file
    require(arm in ('native','triangle'),'Fixed current pilot arm required')
    original=fused.attention;before,after=source();records=[];mask_cache={};handles={};state={'backward_calls':0,'mask_qualifications':0,'first_difference':None}

    def represented(x):return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype))

    def triangle(query,key):
        n=query.shape[2];result=torch.empty((1,8,n,n),device=query.device,dtype=torch.bfloat16)
        handle=triangular_qk[((n+63)//64,(n+63)//64,8)](query[0],key[0,0],result[0],n,*query[0].stride(),*key[0,0].stride(),num_warps=4,num_stages=2,enable_fp_fusion=False)
        handles[n]=handle;return result

    class NativeBackwardQK(torch.autograd.Function):
        @staticmethod
        def forward(ctx,query,key):
            ctx.save_for_backward(query,key);return triangle(query,key)
        @staticmethod
        def backward(ctx,incoming):
            query,key=ctx.saved_tensors;n=query.shape[2]
            require(incoming.dtype==torch.bfloat16 and list(incoming.shape)==[1,8,n,n],'Unchanged represented dense native dScore required')
            gradient=incoming.reshape(8,n,n);q3=query.reshape(8,n,512);k3=key.reshape(8,n,512)
            gq=torch.bmm(gradient,k3).reshape(query.shape)
            gkt=torch.bmm(q3.transpose(1,2),gradient)
            state['backward_calls']+=1
            return gq,gkt.transpose(1,2).reshape(key.shape)

    def canonical(mask,n):
        require(mask.dtype==torch.bfloat16 and list(mask.shape)==[1,1,n,n] and mask.stride()[-2:]==(n,1),'Current full canonical causal BF16 mask geometry required')
        cache_key=(id(mask),mask._version)
        if cache_key in mask_cache and mask_cache[cache_key]() is mask:return True
        flags=[];columns=torch.arange(n,device=mask.device)
        for start in range(0,n,256):
            end=min(start+256,n);rows=torch.arange(start,end,device=mask.device)
            expected=torch.where(columns[None,:]<=rows[:,None],0,-129).to(torch.int16)
            flags.append((mask[0,0,start:end].view(torch.int16)==expected).all())
        require(bool(torch.stack(flags).all().item()),'Actual current mask must be positive0 lower/diag and finite BF16min upper')
        mask_cache[cache_key]=weakref.ref(mask);state['mask_qualifications']+=1;return False

    def current(module,query,key,mask,scaling,recompute):
        # Local/window, inference and unsupported shapes retain the original call.
        if query.shape[-1]!=512 or not torch.is_grad_enabled():return torch.matmul(query,key.transpose(2,3))
        n=query.shape[2]
        require(list(query.shape)==list(key.shape)==[1,8,n,512] and query.dtype==key.dtype==torch.bfloat16
            and query.device==key.device and query.stride()==(n*4096,512,4096,1) and key.stride()[1:]==(0,512,1)
            and 7168<n<=8192 and scaling==1. and recompute is True and module.num_key_value_groups==8,'Original selected global D512 Q/shared-K/scale/recompute geometry required')
        require(torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
            and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is False,'Original current SFT precision flags required')
        base=key[0,0]
        domain=torch.stack((torch.isfinite(query).all(),torch.isfinite(base).all(),query.abs().amax()<=65536,base.abs().amax()<=65536))
        require(bool(domain.all().item()),'Current Q/K finite bounded domain required before future-tile omission')
        reused=canonical(mask,n)
        selected=torch.matmul(query,key.transpose(2,3)) if arm=='native' else NativeBackwardQK.apply(query,key)
        with torch.no_grad():
            native=selected.detach() if arm=='native' else torch.matmul(query,key.transpose(2,3))
            candidate=triangle(query,key) if arm=='native' else selected.detach()
            flags=[]
            for head in range(8):
                # One head-sized temporary, eight device flags and one host sync.
                flags.append((torch.tril(native[0,head]).view(torch.int16)==candidate[0,head].view(torch.int16)).all())
            equal=torch.stack(flags).cpu().tolist()
            record=dict(ordinal=len(records),tokens=n,query=represented(query),key=represented(key),mask=represented(mask),scale=scaling,
                recompute=recompute,grad_enabled=True,finite_bounded_QK=True,mask_canonical=True,mask_guard_reused=reused,
                head_active_bytes_exact_and_future_positive_zero=equal,oracle_outside_autograd=True)
            records.append(record)
            if not all(equal):
                head=equal.index(False);path=output/f'global-QK-first-difference-rank{rank}.safetensors'
                save_file(dict(query=query.detach().cpu().contiguous(),shared_key=base.detach().cpu().contiguous(),mask=mask.detach().cpu().contiguous(),
                    native_head=native[0,head].cpu().contiguous(),candidate_head=candidate[0,head].cpu().contiguous()),str(path))
                state['first_difference']=dict(ordinal=record['ordinal'],head=head,path=str(path),bytes=path.stat().st_size,
                    status='ARITHMETIC_DIFFERENCE_HELD_FIXED_TOLERANCE_F64_REQUIRED',native_not_an_accuracy_reference=True)
                require(path.stat().st_size<=512*2**20,'First actual operand/output retention cap exceeded')
                raise ValueError('Current represented active QK difference retained; fixed-tolerance F64 qualification pending')
            del native,candidate
        return selected

    namespace={**original.__globals__,'_current_QK':current};exec(compile(after,str(SOURCE)+':current-raw-QK-only','exec'),namespace);fused.attention=namespace['attention']
    def restore():fused.attention=original;return fused.attention is original
    return dict(records=records,state=state,compiled_handles=handles,restore=restore,source_inverse_exact=True,
        original_attention_source_sha256=hashlib.sha256(before.encode()).hexdigest(),candidate_attention_source_sha256=hashlib.sha256(after.encode()).hexdigest())
