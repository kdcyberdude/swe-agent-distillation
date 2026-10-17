"""Full natural32K native forward/VJP bytes for incremental global attention.

Compare the current persistent-PDS provider with token-range calls preserving
its query256 and per-head order. NaN future K/V tests prefix access. This is
correctness evidence only, not a provider speed comparison or MFU admission.
"""
import argparse
import copy
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_half_score_delta_probe as setup
    from . import large_sft_global_token_stream as stream
    from . import large_sft_score_delta_attention as current
    from . import large_sft_persistent_score_delta_run as persistent
except ImportError:
    import large_sft_half_score_delta_probe as setup
    import large_sft_global_token_stream as stream
    import large_sft_score_delta_attention as current
    import large_sft_persistent_score_delta_run as persistent

base=setup.base


def mismatches(torch,actual,expected):
    # A full natural32K bool.sum() can create a four-GiB int64 temporary.
    return sum(int(torch.count_nonzero(actual[:,:,start:start+1024].view(torch.int16)
        !=expected[:,:,start:start+1024].view(torch.int16)))
        for start in range(0,actual.shape[2],1024))


def operations(torch,q,k,v,actual_go,plan,output,card,props,evidence,began,metrics):
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_global_token_stream_bytes_v1',physical_gpu=card,
        source_sha256=plan['source_sha256'],evidence_sha256=evidence,runtime_uuid=str(props.uuid),
        total_tokens=q.shape[2],block=1024,cases=[],complete=False,
        scope=__doc__,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=setup.setup.time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    total=q.shape[2];assert total==32212 and tuple(q.shape)==(1,32,total,512)
    cursor=SimpleNamespace(window=('forward',59))
    def new_state():return current.ownership.State(torch,cursor,total,(0,1,2,3),32140)
    ref_state,stream_state=new_state(),new_state()
    active=[ref_state];warm=dict(objective=1,joint_calls=0)
    def state(_torch):return active[0],warm
    native_forward_factory=FunctionType(current.create.__code__,{**vars(current),'state':state},'create')
    native_forward_factory.__kwdefaults__=dict(current.create.__kwdefaults__)
    reference_forward=native_forward_factory(torch,enabled=True).forward
    packed_core=current.backward.packing.parent.packed.create(torch,enabled=True)
    namespace={**vars(current),'state':state,'_persistent':persistent.kernel}
    exec(compile(persistent.source(),__file__+':current_PDS_control','exec'),namespace)
    reference_backward,_,_=namespace['compute'](torch,packed_core)
    current_inner=inspect.getclosurevars(reference_backward).nonlocals['operation']
    current_step=stream.compile_step(current.source(),current_inner.__globals__)
    exporter=current.exporter.bind(torch,plan['upstream'],plan['license'],plan['stats_build_directory'])
    def export(logits,start,length):
        high,low,p,statistics=exporter.pack(logits,start,length,True)
        active[0].export(statistics,start,length)
        return high,low,p
    native_operation,_,_=current.backward.compute(torch,packed_core)
    forward_step=stream.compile_step(current.backward.source(),
        {**native_operation.__globals__,'_native_probability':export})
    frame=stream.Frame(torch,total,q.device,forward_step,current_step)
    versions=[x._version for x in (q,k,v,actual_go)]
    expected=reference_forward(q,k,v,None)
    active[0]=stream_state
    actual=torch.empty_like(expected)
    for start in range(0,total,1024):
        end=min(total,start+1024)
        actual[:,start:end].copy_(frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start))
    forward_bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
    published_bits=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in ((frame.k,k),(frame.v,v))]
    report.update(all_current_native_forward_bytes=forward_bits,published_KV_bits=published_bits,
        future_KV_initialized_NaN=True,native_probability_calls=ref_state.stored,
        streamed_probability_calls=stream_state.stored)
    publish();assert forward_bits and all(published_bits),'Current native incremental forward/KV bytes differ'
    assert ref_state.stored==stream_state.stored
    del expected,actual
    def snapshot(template):
        assert template.context is None and template.consumed==0
        value=copy.copy(template)
        value.values=dict(template.values);value.forward_calls=dict(template.forward_calls)
        return value
    templates=(ref_state,stream_state)
    from safetensors.torch import save_file
    dense=torch.randn(actual_go.shape,device=q.device,dtype=q.dtype,
        generator=torch.Generator(device=q.device).manual_seed(19))
    dense_path=output/'dense_incoming.safetensors'
    save_file(dict(incoming=dense.cpu().contiguous()),str(dense_path))
    report['dense_input']=dict(path=str(dense_path),sha256=base.sha(dense_path),generator='CUDA',seed=19)
    for name,incoming in (('actual',actual_go),('dense',dense)):
        cursor.window=('backward',59)
        states=[snapshot(value) for value in templates]
        active[0]=states[0]
        expected=reference_backward(torch,q,k,v,None,incoming)
        states[0].finish()
        active[0]=states[1];frame.begin_backward()
        actual=tuple(torch.empty_like(value) for value in (q,k,v))
        parts=[(s,min(total,s+1024)) for s in range(0,total,1024)]
        with states[1].compute(total,4):
            for start,end in reversed(parts):
                outputs=frame.backward(q[:,:,start:end],incoming[:,start:end],start)
                for destination,value in zip(actual,outputs):destination[:,:,start:end].copy_(value)
        frame.backward_cursor.finish();states[1].finish()
        bits=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in zip(actual,expected)]
        row=dict(incoming=name,all_current_native_DQ_DK_DV_bytes=bits,
            differing_coordinates=[0 if same else mismatches(torch,a,b) for same,a,b in zip(bits,actual,expected)],
            reference_statistics=states[0].report(),stream_statistics=states[1].report(),
            forward_token_calls=frame.forward_cursor.calls,backward_token_calls=frame.backward_cursor.calls,
            passed=all(bits))
        report['cases'].append(row);publish()
        assert row['passed'],'Current persistent-PDS incremental gradient bytes differ'
        del expected,actual,outputs,states
    assert versions==[x._version for x in (q,k,v,actual_go)]
    report.update(complete=True,passed=True,operands_unmutated=True)
    publish();setup.setup.signal.alarm(0)


def run(plan,output):
    function=FunctionType(setup.run.__code__,{**vars(setup),'operations':operations},'run')
    return function(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
