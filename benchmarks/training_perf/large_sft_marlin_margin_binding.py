"""Provisional GPU3 apply binding; requires the full geometry operation gate.

First use of every actual M/N/K checks the default ABI against public output
and124SM output against FP64 on16 actual input rows and every output column.
Only warmup may run these checks. Existing owner/cache and VJP code stay active.
"""
from contextlib import contextmanager
from pathlib import Path

try:
    from . import large_sft_marlin_margin_shapes as candidate,large_sft_marlin_weight_decode_v3 as decoder
    from . import large_sft_rmsnorm_oracle as metrics,large_sft_run as base
    from .large_sft_marlin_fused_vjp_probe import accurate
    from .large_sft_prepared_transport_capture import prepared_groups
    from .large_sft_stage_prepared import identity
except ImportError:
    import large_sft_marlin_margin_shapes as candidate,large_sft_marlin_weight_decode_v3 as decoder
    import large_sft_rmsnorm_oracle as metrics,large_sft_run as base
    from large_sft_marlin_fused_vjp_probe import accurate
    from large_sft_prepared_transport_capture import prepared_groups
    from large_sft_stage_prepared import identity

FAILED=[]


def actual_reference(torch,matrix,packed,scales,indices,*,n,k):
    selected=torch.linspace(0,matrix.shape[0]-1,16,device=matrix.device,dtype=torch.int64)
    rows=matrix.detach().index_select(0,selected).double()
    reference=torch.empty((16,n),device=matrix.device,dtype=torch.float64)
    for first in range(0,n,512):
        count=min(512,n-first)
        weight=decoder.decode(packed,scales,indices,n=count,k=k,group_n=n,offset=first)
        reference[:,first:first+count]=rows@weight.double().T
        del weight
    return selected,reference


class Binding:
    def __init__(self,torch,marlin,policy,cache,adapter,output):
        assert torch.cuda.current_device()==cache.owner.device.index==3
        assert not cache.closed and not cache.failed and cache.owner.active
        assert cache.owner.native._native_prepared is cache
        self.torch,self.marlin,self.policy,self.cache,self.adapter,self.output=torch,marlin,policy,cache,adapter,Path(output)
        self.original=marlin.apply_gptq_marlin_linear;self.generation=cache.owner.generation
        self.groups={};self.checked=set();self.warmup=True
        self.temporary=torch.empty(candidate.SCRATCH,device=cache.owner.device,dtype=torch.float32)
        self.locks=torch.zeros(128*4,device=cache.owner.device,dtype=torch.int32)
        self.stats=dict(active=True,physical_gpu=3,SM_count=124,original_SM_count=128,arithmetic_partition_changed=True,
            calls=0,checked_cases=[],complete=False,restored=False,failed=False,scratch_bytes=candidate.SCRATCH*4,
            scratch_retired=False,workspace_bytes=128*4*4,workspace_retired=False,
            actual_input_FP64_rows=16,all_output_columns_checked=True,full_model_or_quality_qualified=False)

    def group(self,weight,scale):
        assert not self.cache.closed and not self.cache.failed and self.cache.owner.active
        assert self.cache.owner.generation==self.generation and self.cache.owner.native._native_prepared is self.cache
        assert self.torch.cuda.current_device()==3 and self.torch.cuda.current_stream(3).cuda_stream==self.cache.stream
        key=id(weight),id(scale)
        if key not in self.groups:
            descriptions=prepared_groups(self.policy,self.cache)
            self.groups={tuple(id(t) for t in values):(descriptions[tuple(id(t) for t in values)],stamps)
                for values,stamps in self.cache.values.values()}
        description,stamps=self.groups[key]
        assert tuple(identity(t) for t in (weight,scale))==stamps,'Prepared projection storage changed'
        return description

    def apply(self,input,weight,weight_scale,weight_zp,workspace,wtype,
              output_size_per_partition,input_size_per_partition,input_global_scale=None,bias=None,
              use_fp32_reduce=True,input_dtype=None):
        torch=self.torch;n,k=output_size_per_partition,input_size_per_partition
        assert input.is_cuda and input.device.index==3 and input.dtype==torch.bfloat16
        assert input.shape[-1]==k and (n,k) in candidate.SHAPES
        assert weight_zp.numel()==0 and bias is None and input_global_scale is None
        assert use_fp32_reduce is True and input_dtype==torch.bfloat16
        assert wtype==self.marlin_scalar and self.marlin.should_use_atomic_add_reduce(input.numel()//k,n,k,input.device,input.dtype) is False
        description=self.group(weight,weight_scale);assert tuple(description['group_shape'])==(n,k)
        matrix=input.reshape(-1,k);m=matrix.shape[0];assert m in candidate.ROWS
        output=torch.empty((m,n),device=input.device,dtype=input.dtype)
        key=m,n,k
        if key not in self.checked:
            assert self.warmup,'New numerical geometry first encountered after warmup'
            native=self.original(input,weight,weight_scale,weight_zp,workspace,wtype,n,k,
                input_global_scale=input_global_scale,bias=bias,use_fp32_reduce=use_fp32_reduce,input_dtype=input_dtype).reshape(m,n)
            default=self.adapter.run(torch,matrix,weight,weight_scale,self.locks,output,self.temporary,128)
            if not torch.equal(default.view(torch.int16),native.view(torch.int16)):
                from safetensors.torch import save_file
                path=self.output/'first_SM_margin_actual_ABI_difference.safetensors'
                save_file(dict(input=matrix.detach().cpu().contiguous(),default128=default.detach().cpu().contiguous(),
                    native=native.detach().cpu().contiguous()),str(path))
                self.stats['ABI_failure_tensors']=dict(path=str(path),sha256=base.sha(path))
                raise AssertionError('Default128 ABI changed actual native output')
            value=self.adapter.run(torch,matrix,weight,weight_scale,self.locks,output,self.temporary,124)
            selected,reference=actual_reference(torch,matrix,weight,weight_scale,self.cache.indices,n=n,k=k)
            checks={name:metrics.metric(torch,actual.index_select(0,selected),reference)
                for name,actual in (('native_FP64',native),('candidate_FP64',value))}
            row=dict(shape=[m,n,k],description=description,actual_input_rows=selected.cpu().tolist(),
                checked_output_coordinates=16*n,native128_all_output_BF16_words_exact=True,checks=checks,
                different_native_BF16_words=int((value.view(torch.int16)!=native.view(torch.int16)).sum()),passed=accurate(checks))
            self.stats['checked_cases'].append(row)
            if not row['passed']:
                from safetensors.torch import save_file
                path=self.output/'first_SM_margin_actual_input_difference.safetensors'
                save_file(dict(input=matrix.detach().cpu().contiguous(),candidate=value.detach().cpu().contiguous(),
                    native=native.detach().cpu().contiguous(),selected_FP64=reference.cpu().contiguous()),str(path))
                row['failure_tensors']=dict(path=str(path),sha256=base.sha(path))
                raise AssertionError('Original actual-input FP64/excess/finite/outlier gate')
            self.checked.add(key);self.stats['complete']=len(self.checked)==42
        else:value=self.adapter.run(torch,matrix,weight,weight_scale,self.locks,output,self.temporary,124)
        self.stats['calls']+=1
        return value.reshape(*input.shape[:-1],n)

    def begin_measured_updates(self):
        assert self.checked=={(m,n,k) for m in candidate.ROWS for n,k in candidate.SHAPES}
        assert self.stats['complete'] and all(row['passed'] for row in self.stats['checked_cases'])
        self.warmup=False


@contextmanager
def binding(torch,marlin,policy,cache,*,rank,operation,output):
    if rank!=3:
        assert rank in (0,1,2,4,5)
        yield dict(active=False,physical_gpu=rank,calls=0,restored=True,scratch_retired=True)
        return
    assert base.sha(operation['path'])==operation['sha256']
    proof=base.read(operation['path'])
    assert proof['all42_fixed_FP64_and_semantic_cases_passed'] and proof['missing_group_geometries_cost_passed']
    assert proof['tested_adapter_source_sha256']==base.sha(candidate.__file__)
    assert proof['tested_binding_geometry_CPP_sha256']==base.sha(Path(candidate.__file__).with_suffix('.cpp'))
    assert proof['tested_adapter_library_sha256']==base.sha(proof['adapter_library'])
    assert proof['tested_vllm_library_sha256']==base.sha(proof['vllm_library'])
    adapter=candidate.Adapter(proof['adapter_library'],proof['vllm_library'])
    guard=Binding(torch,marlin,policy,cache,adapter,output)
    from vllm.scalar_type import scalar_types
    guard.marlin_scalar=scalar_types.uint4b8
    observed=guard.apply;marlin.apply_gptq_marlin_linear=observed
    try:
        yield guard
        assert marlin.apply_gptq_marlin_linear is observed
        guard.begin_measured_updates()
        torch.cuda.current_stream(3).synchronize()
        marlin.apply_gptq_marlin_linear=guard.original;guard.temporary=guard.locks=None
        guard.stats.update(restored=True,scratch_retired=True,workspace_retired=True)
    except BaseException:
        guard.stats['failed']=True
        if marlin.apply_gptq_marlin_linear is observed:marlin.apply_gptq_marlin_linear=guard.original
        FAILED.append(guard)
        raise
