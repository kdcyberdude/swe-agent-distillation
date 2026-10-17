"""Screen larger statistics/DQ row groups; retain original local DK/DV tree.

M32/M64 query grouping is prospective. Require all S/R/Z and all three
gradient bytes against the currently selected launch provider before timing.
No model/accuracy/MFU admission is granted by this operation screen.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_local_vjp_launch_probe as parent
    from . import large_sft_local_launch_tuned as current
except ImportError:
    import large_sft_local_vjp_launch_probe as parent
    import large_sft_local_launch_tuned as current

base=parent.base
ROWS=(32,64)


def geometry(total,index,rows):
    assert index in (0,1,2) and rows in (16,*ROWS)
    m=16 if index==2 else rows
    grid=((total+31)//32,16) if index==2 else ((total+m-1)//m,32)
    return m,grid


def operation(torch,q,k,v,actual_go,plan,output,card,props,evidence,began):
    native=parent.native
    assert native.M==16 and native.N==32
    kernels=native.kernels();total=q.shape[2]
    configurations=current.LAUNCHES[torch.cuda.get_device_capability()]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_local_query_rows_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        unchanged_DK_DV_M16_N32_and_descending_sibling_order=True,
        baseline_launches=configurations,cases=[],complete=False,
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=parent.time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def buffers():
        return (tuple(torch.empty((32,total),device=q.device,dtype=torch.float32) for _ in range(3)),
            tuple(torch.empty_like(x,memory_format=torch.contiguous_format) for x in (q,k,v)))
    def launch(index,rows,go,stats,gradients):
        m,grid=geometry(total,index,rows)
        warps,stages=configurations[index]
        if rows>16 and index<2:warps=8
        options=dict(M=m,N=32,num_warps=warps,num_stages=stages,
            enable_fp_fusion=False,enable_reflect_ftz=False)
        common=(q,k,v,go,*stats)
        strides=(q.stride(1),q.stride(2),k.stride(1),k.stride(2),go.stride(2),go.stride(1))
        if index==0:kernels[0][grid](*common,total,*strides,**options)
        elif index==1:kernels[1][grid](*common,gradients[0],total,*strides,**options)
        else:kernels[2][grid](*common,*gradients[1:],total,*strides,**options)
    generator=torch.Generator(device='cpu').manual_seed(19)
    dense=(torch.randn(actual_go.shape,generator=generator,dtype=torch.bfloat16)*.001).to('cuda')
    versions=[x._version for x in (q,k,v,actual_go,dense)]
    from triton.runtime.errors import OutOfResources
    for name,go in (('actual',actual_go),('dense',dense)):
        reference_stats,reference_gradients=buffers()
        for index in range(3):launch(index,16,go,reference_stats,reference_gradients)
        def whole(rows):
            s,g=buffers()
            for i in range(3):launch(i,rows,go,s,g)
            return s,g
        baseline=parent.timing.timed(torch,lambda:whole(16)) if name=='actual' else None
        for rows in ROWS:
            stats,gradients=buffers()
            actual=expected=None
            row=dict(incoming=name,query_rows=rows,passes=[],passed=False)
            report['cases'].append(row);publish()
            for index in range(3):
                try:launch(index,rows,go,stats,gradients)
                except OutOfResources as error:
                    row['compilation_resource_error']=str(error);publish();break
                actual=stats if index==0 else gradients[:1] if index==1 else gradients[1:]
                expected=reference_stats if index==0 else reference_gradients[:1] if index==1 else reference_gradients[1:]
                bits=[torch.equal(a.view(torch.int32 if a.dtype==torch.float32 else torch.int16),
                    b.view(torch.int32 if b.dtype==torch.float32 else torch.int16)) for a,b in zip(actual,expected)]
                row['passes'].append(dict(pass_index=index,all_full_output_bytes=bits,
                    elements_checked=sum(x.numel() for x in actual)))
                publish()
                if not all(bits):break
            else:
                row['passed']=True
                if name=='actual':
                    proposed=parent.timing.timed(torch,lambda:whole(rows))
                    row.update(timing=dict(current=baseline,candidate=proposed),
                        whole_three_pass_speedup=baseline['median_seconds']/proposed['median_seconds'])
                publish()
            del stats,gradients,actual,expected
        del reference_stats,reference_gradients
    assert versions==[x._version for x in (q,k,v,actual_go,dense)]
    report.update(complete=True,operands_unmutated=True)
    publish();parent.signal.alarm(0)


def run(plan,output):
    source=inspect.getsource(parent.run)
    cut=source.index('    assert native.M == 16 and native.N == 32\n')
    setup=source[:cut]+'    return _operation(torch,q,k,v,actual_go,plan,output,card,props,evidence,began)\n'
    namespace={**vars(parent),'_operation':operation}
    exec(compile(setup,__file__+':current_input_setup','exec'),namespace)
    return namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
