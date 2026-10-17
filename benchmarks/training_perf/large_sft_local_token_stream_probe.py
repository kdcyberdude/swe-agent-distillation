"""Full natural32K local forward/statistics/VJP bytes with two-block Q/dO.

Compare the currently selected QK-batch/per-head-PV forward and M16/N32
three-pass VJP. Keep K/V future rows and unpublished Q/dO ring slots NaN.
No timing, model integration, MFU or training-quality admission.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_local_query_rows_probe as setup
    from . import large_sft_local_token_stream as stream
except ImportError:
    import large_sft_local_query_rows_probe as setup
    import large_sft_local_token_stream as stream

base=setup.base


def operation(torch,q,k,v,actual_go,plan,output,card,props,evidence,began):
    output.mkdir(parents=True,exist_ok=False)
    total=q.shape[2]
    assert (total,k.shape[1],q.shape[-1])==(32212,16,256)
    report=dict(schema='large_sft_local_token_stream_bytes_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        block=1024,ring=2048,total_tokens=total,cases=[],complete=False,
        scope=__doc__,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=setup.parent.time.monotonic()-began,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    forward=stream.current.forward.create(torch,enabled=True).forward
    original=inspect.getclosurevars(forward).nonlocals['compute']
    namespace=dict(original.__globals__)
    exec(compile(stream.forward_source(),__file__+':forward_range_inverse','exec'),namespace)
    frame=stream.Frame(torch,total,q.device,namespace['_compute'])
    versions=[x._version for x in (q,k,v,actual_go)]
    expected=forward(q,k,v,1024);actual=torch.empty_like(expected)
    for start in range(0,total,1024):
        end=min(total,start+1024)
        actual[:,start:end].copy_(frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start))
    bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
    published=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in ((frame.k,k),(frame.v,v))]
    report.update(all_current_native_forward_bytes=bits,published_KV_bytes=published,
        forward_calls=frame.forward_cursor.calls,future_KV_and_ring_initialized_NaN=True)
    publish();assert bits and all(published),'Current native local incremental forward/KV bytes differ'
    del expected,actual
    from safetensors.torch import save_file
    dense=torch.randn(actual_go.shape,device=q.device,dtype=q.dtype,
        generator=torch.Generator(device=q.device).manual_seed(19))*.001
    path=output/'dense_incoming.safetensors'
    save_file(dict(incoming=dense.cpu().contiguous()),str(path))
    report['dense_input']=dict(path=str(path),sha256=base.sha(path),generator='CUDA',seed=19)
    reference_kernels=stream.native.kernels()
    launches=stream.current.LAUNCHES[torch.cuda.get_device_capability()]
    for name,incoming in (('actual',actual_go),('dense',dense)):
        statistics=tuple(torch.empty((32,total),device=q.device,dtype=torch.float32) for _ in range(3))
        expected=tuple(torch.empty_like(value,memory_format=torch.contiguous_format) for value in (q,k,v))
        common=(q,k,v,incoming,*statistics)
        strides=(q.stride(1),q.stride(2),k.stride(1),k.stride(2),incoming.stride(2),incoming.stride(1))
        for index,(function,(warps,stages)) in enumerate(zip(reference_kernels,launches)):
            tile,heads=(16,32) if index<2 else (32,16)
            outputs=() if index==0 else expected[:1] if index==1 else expected[1:]
            function[((total+tile-1)//tile,heads)](*common,*outputs,total,*strides,
                M=16,N=32,num_warps=warps,num_stages=stages,
                enable_fp_fusion=False,enable_reflect_ftz=False)
        actual=tuple(torch.empty_like(value) for value in expected)
        frame.begin_backward()
        for start in reversed(range(0,total,1024)):
            end=min(total,start+1024)
            outputs=frame.backward(q[:,:,start:end],incoming[:,start:end],start)
            for destination,value in zip(actual,outputs):destination[:,:,start:end].copy_(value)
        frame.ring.cursor.finish()
        stats_bits=[torch.equal(a.view(torch.int32),b.view(torch.int32)) for a,b in zip(frame.statistics,statistics)]
        gradient_bits=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in zip(actual,expected)]
        row=dict(incoming=name,all_current_FP32_statistics_bytes=stats_bits,
            all_current_DQ_DK_DV_bytes=gradient_bits,
            differing_gradient_coordinates=[int((a.view(torch.int16)!=b.view(torch.int16)).sum()) for a,b in zip(actual,expected)],
            backward_calls=frame.ring.cursor.calls,passed=all(stats_bits+gradient_bits))
        report['cases'].append(row);publish()
        assert row['passed'],'Current native local incremental statistics/VJP bytes differ'
        del expected,actual,statistics,common,outputs
    assert versions==[x._version for x in (q,k,v,actual_go)]
    report.update(complete=True,passed=True,operands_unmutated=True)
    publish();setup.parent.signal.alarm(0)


def run(plan,output):
    function=FunctionType(setup.run.__code__,{**vars(setup),'operation':operation},'run')
    return function(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
