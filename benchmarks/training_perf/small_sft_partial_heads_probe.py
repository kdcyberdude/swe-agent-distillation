"""Retained-input H7/H1 compute screen; excludes transport and full FP32 gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--extension',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)!=1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU required')
    import torch
    from safetensors.torch import load_file
    import small_sft_compressible as storage
    import small_sft_partial_heads as partial
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    metadata = json.loads((args.capture/'metadata.json').read_text())
    path = args.capture/'operands.safetensors'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['sha256']
    assert metadata['scale']==1. and metadata['dropout']==0. and metadata['mask_is_none'] and metadata['is_causal']
    cpu = load_file(str(path))

    def restore(name):
        info = metadata[name]
        result = torch.empty_strided(info['shape'],info['stride'],device='cuda',dtype=cpu[name].dtype)
        result.copy_(cpu[name]);return result
    q,k,v,g = [restore(n) for n in ('query','key','value','incoming')]
    q=q.transpose(1,2);k,v=[t.transpose(1,2).expand_as(q) for t in (k,v)]
    extension = storage.load(args.extension)
    arenas = [storage.Arena(extension) for _ in range(3)]
    control = partial.current.build(torch,column_output=False,arena=arenas[0])
    changed = {h:partial.build(torch,heads=h,arena=arenas[i]) for i,h in enumerate((7,1),1)}
    args.output.mkdir(parents=True,exist_ok=False)
    y,lse=control.forward(q,k,v)
    reference=control.backward(g,q,k,v,y,lse)
    inputs = {}
    for h in (7,1):
        start,stop = (0,7) if h==7 else (7,8)
        tensors = [t[:,:,start:stop] for t in (q,k,v,g)]
        if h==1:
            tensors = [t.contiguous() for t in tensors]
        inputs[h]=tensors
    report = dict(scope='Compressed full-product H7/H1 compute-only screen. H7 retains original H8 input strides; H1 operands are packed outside timing to represent received contiguous inputs. Transport/packing/model cost excluded, no MFU or original full-FP32 qualification claim. All per-head BF16 gradients retained before native HF head sum.',
        GPU_UUID=visible[0],capability=list(torch.cuda.get_device_capability()),capture_sha256=metadata['sha256'],
        extension_sha256=hashlib.sha256(args.extension.read_bytes()).hexdigest(),proofs={h:p.proof for h,p in changed.items()},cases={})
    try:
        for label,h in [('control_before',8),('head7',7),('head1',1),('control_after',8)]:
            implementation = control if h==8 else changed[h]
            a,b,c,d = (q,k,v,g) if h==8 else inputs[h]
            start,stop = (0,8) if h==8 else (0,7) if h==7 else (7,8)
            actual_y,actual_lse = implementation.forward(a,b,c)
            actual = implementation.backward(d,a,b,c,actual_y,actual_lse)
            checks = {}
            for name,x,z in [('Y',actual_y,y[:,:,start:stop]),('LSE',actual_lse,lse[:,start:stop])]+[(name,x,z[:,:,start:stop]) for name,x,z in zip(('dQ','dK_per_head','dV_per_head'),actual,reference)]:
                delta=x.float()-z.float()
                error=float(delta.square().sum(dtype=torch.float64));norm=float(z.float().square().sum(dtype=torch.float64))
                maximum=float(delta.abs().max());peak=float(z.float().abs().max())
                relative=(error/norm)**.5 if norm else 0. if not error else float('inf')
                scaled=maximum/peak if peak else 0. if not maximum else float('inf')
                checks[name]=dict(finite=bool(torch.isfinite(x).all() & torch.isfinite(z).all()),relative_L2=relative,max_error_over_reference_peak=scaled,byte_equal=torch.equal(x.contiguous().view(torch.uint8),z.contiguous().view(torch.uint8)))
                assert checks[name]['finite'] and relative<=.02 and scaled<=.20
                if name in ('Y','LSE'):
                    assert checks[name]['byte_equal']
            del actual,actual_y,actual_lse,x,z,delta
            times={}
            for phase in ('forward','backward'):
                samples=[];walls=[]
                for _ in range(7):
                    begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    torch.cuda.synchronize();started=time.monotonic();begin.record()
                    result = implementation.forward(a,b,c) if phase=='forward' else implementation.backward(d,a,b,c,y[:,:,start:stop],lse[:,start:stop])
                    end.record();end.synchronize()
                    samples.append(begin.elapsed_time(end)/1000);walls.append(time.monotonic()-started);del result
                times[phase]=dict(event_seconds=samples,wall_seconds=walls,median_event_seconds=statistics.median(samples),median_wall_seconds=statistics.median(walls))
            report['cases'][label]=dict(native_differences=checks,timing=times)
            report['allocator']=torch.cuda.memory_stats();report['external']=extension.stats()
            (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(json.dumps(dict(case=label,seconds={k:v['median_event_seconds'] for k,v in times.items()},native=checks)),flush=True)
        stats=report['allocator']
        assert stats['num_alloc_retries']==stats['num_ooms']==0
        assert stats['reserved_bytes.all.peak']+report['external']['peak_bytes']<=12*2**30
    finally:
        for arena in arenas:arena.close()
        report['external_after_close']=extension.stats()
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    assert report['external_after_close']['live_bytes']==report['external_after_close']['live_allocations']==report['external_after_close']['cleanup_errors']==0


if __name__ == '__main__':
    main()
