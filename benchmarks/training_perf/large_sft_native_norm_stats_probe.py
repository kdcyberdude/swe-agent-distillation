"""Native RMSNorm statistics/full-VJP bytes, fixed FP64 gates and timing."""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_native_norm_stats as candidate
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_native_norm_stats as candidate
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second norm screen')))
    signal.alarm(300);began = time.monotonic()
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(18*2**30/props.total_memory)
    backend = candidate.bind(torch,plan['build_directory'])
    vjp = candidate.create_vjp(backend.stats)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_native_norm_stats_operation_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],cases=[],timings=[],complete=False,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),policy=metrics.POLICY,
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def native_stats(x,g,w):
        xf=x.float();gf=(g*w).float() if w is not None else g.float()
        return torch.rsqrt(xf.square().mean(-1,keepdim=True)+1e-6),(gf*xf).sum(-1,keepdim=True)
    def bits(a,b):return torch.equal(a.view(torch.int32 if a.dtype==torch.float32 else torch.int16),
        b.view(torch.int32 if b.dtype==torch.float32 else torch.int16))
    torch.manual_seed(19)
    for record in plan['captures']:
        assert base.sha(record['path']) == record['sha256']
        saved = {k:v.cuda() for k,v in load_file(record['path']).items()}
        for layout in ('hidden','head_major','token_major_strided_gradient'):
            x,g = saved['inputs'].reshape(1,128,-1),saved['incoming'].reshape(1,128,-1)
            if layout != 'hidden':
                x,g = x.reshape(1,4,32,-1),g.reshape(1,4,32,-1)
                if layout == 'token_major_strided_gradient':
                    x = x.transpose(1,2).contiguous().transpose(1,2)
                    storage = torch.empty((*g.shape[:-1],g.shape[-1]*2),device='cuda',dtype=g.dtype)
                    storage[...,::2] = g;g = storage[...,::2]
            w = saved.get('weight')
            for kind in ('actual','dense','tiny','zero_gradient','zero_input'):
                local_x = torch.zeros_like(x) if kind=='zero_input' else x
                go = (torch.randn_like(g) if kind=='dense' else g*.00001 if kind=='tiny'
                    else torch.zeros_like(g) if kind=='zero_gradient' else g)
                r,dr = backend.stats(local_x,go,w)
                nr,nd = native_stats(local_x,go,w)
                dx,ndx = vjp(torch,local_x,w,go),candidate.parent.vjp(torch,local_x,w,go)
                row = dict(capture=Path(record['path']).name,layout=layout,incoming=kind,
                    full_native_R_DR_DX_bytes=[bits(r,nr),bits(dr,nd),bits(dx,ndx)],passed=False)
                report['cases'].append(row);publish()
                assert all(row['full_native_R_DR_DX_bytes']),'Native norm statistics/VJP bits differ'
                xf=local_x.double();gf=(go*w).double() if w is not None else go.double()
                rf=(xf.square().mean(-1,keepdim=True)+1e-6).rsqrt()
                reference=gf*rf+((-.5*(gf*xf).sum(-1,keepdim=True))*rf.pow(3)/xf.shape[-1])*(2*xf)
                row['FP64'] = metrics.metric(torch,dx,reference)
                m=row['FP64']
                assert m['finite'] and m['relative_L2']<=.005 and m['max_representation_excess_over_RMS']<=.02 and m['significant_outlier_count']==0,'Fixed represented-stage FP64 gate failed'
                row['passed']=True;publish()
                del r,dr,nr,nd,dx,ndx,xf,gf,rf,reference,go,local_x
            del x,g
        del saved
    # Repeat retained complete rows to natural sequence length for operation cost;
    # this is neither a new training fixture nor useful-32K training evidence.
    for record in plan['captures']:
        saved={k:v.cuda() for k,v in load_file(record['path']).items()}
        d=saved['inputs'].shape[-1]
        heads=1 if d==5376 else 32
        x=saved['inputs'].repeat((heads*32140+127)//128,1)[:heads*32140].reshape(1,heads,32140,d)
        g=saved['incoming'].repeat((heads*32140+127)//128,1)[:heads*32140].reshape_as(x)
        w=saved.get('weight')
        native=candidate.parent.vjp(torch,x,w,g);actual=vjp(torch,x,w,g)
        exact=bits(native,actual);assert exact,'Full geometry norm VJP differs'
        del native,actual
        times={arm:timing.timed(torch,lambda fn=fn:fn(torch,x,w,g))
            for arm,fn in (('native',candidate.parent.vjp),('joint',vjp))}
        report['timings'].append(dict(capture=Path(record['path']).name,shape=list(x.shape),
            full_native_VJP_bytes=exact,timing=times,
            speedup=times['native']['median_seconds']/times['joint']['median_seconds']))
        publish();del x,g,saved
    report.update(complete=True,passed=all(r['passed'] for r in report['cases']))
    publish();signal.alarm(0)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
