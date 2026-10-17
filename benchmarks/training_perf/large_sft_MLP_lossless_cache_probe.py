"""Bounded VRAM capacity/latency screen on all actual layer9 MLP values.

Reuse the existing integer-only codec. No training integration or arithmetic
change; compare raw device storage with lossless storage for32 natural blocks.
"""
import argparse
import os
from pathlib import Path
import signal
import statistics
import time

try:
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_run as base
except ImportError:
    import large_sft_lossless_boundary as codec
    import large_sft_run as base


def records(plan):
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    metadata=base.read(plan['cache_metadata']['path'])
    assert base.sha(plan['cache_metadata']['path'])==plan['cache_metadata']['sha256']
    assert metadata['complete'] and metadata['capture'] and metadata['all4_group_shapes_present']
    groups=[]
    for stem in ('groupN43008K5376','groupN5376K21504'):
        group=[row for row in metadata['records'] if row['stem']==stem]
        assert len(group)==32
        for row in group:
            assert plan['source_sha256'][row['path']]==row['sha256']
            assert base.sha(row['path'])==row['sha256']
        groups.append(group)
    return list(zip(*groups))


def load_block(torch,gateup,down,index):
    from safetensors import safe_open
    with safe_open(gateup['path'],framework='pt',device='cpu') as reader:joined=reader.get_tensor('output')
    with safe_open(down['path'],framework='pt',device='cpu') as reader:last=reader.get_tensor('output')
    tokens=1024 if index<31 else 468
    assert tuple(joined.shape)==(tokens,43008) and tuple(last.shape)==(tokens,5376)
    assert joined.dtype==last.dtype==torch.bfloat16
    assert bool(torch.isfinite(joined).all()) and bool(torch.isfinite(last).all())
    return torch.cat([joined[:,:21504].reshape(-1),joined[:,21504:].reshape(-1),last.reshape(-1)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=base.read(args.plan);pairs=records(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    assert not args.output.exists();args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('MLP cache120second bound')))
    signal.alarm(120)
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    cap=12*2**30;torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)
    incoming_fill=torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory=False
    began=time.monotonic();report=dict(schema='large_sft_actual_MLP_lossless_cache_probe_v1',physical_gpu=card,
        source_sha256=plan['source_sha256'],cache_metadata=plan['cache_metadata'],complete=False,blocks=[],
        allocator_cap_bytes=cap,model_integrated=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        base.write(args.output/'result.json',report)
    def timed(call):
        torch.cuda.synchronize();start=time.perf_counter();result=call();torch.cuda.synchronize()
        return result,time.perf_counter()-start
    try:
        raw=torch.empty(32212*48384,device='cuda',dtype=torch.bfloat16)
        retained=[];offset=0
        for index,(gateup,down) in enumerate(pairs):
            cpu=load_block(torch,gateup,down,index);value=cpu.to(device='cuda');del cpu
            version=value._version;slot=raw[offset:offset+value.numel()];offset+=value.numel()
            slot.copy_(value)
            packed,meta=codec.encode(torch,value);restored=codec.decode(torch,packed,meta)
            assert torch.equal(value.view(torch.int16),restored.view(torch.int16));del restored
            samples=dict(raw_store=[],encode=[],decode=[])
            for _ in range(3):
                _,seconds=timed(lambda:slot.copy_(value));samples['raw_store'].append(seconds)
                result,seconds=timed(lambda:codec.encode(torch,value));samples['encode'].append(seconds);del result
                result,seconds=timed(lambda:codec.decode(torch,packed,meta));samples['decode'].append(seconds);del result
            assert value._version==version and torch.equal(slot.view(torch.int16),value.view(torch.int16))
            retained.append((packed,meta));report['blocks'].append(dict(index=index,tokens=value.numel()//48384,
                raw_bytes=value.numel()*2,packed_bytes=packed.numel(),escaped_blocks=meta['escaped_blocks'],
                full_BF16_bits_equal=True,input_unmutated=True,samples=samples,
                median_seconds={name:statistics.median(values) for name,values in samples.items()}))
            del value,slot;publish()
        assert offset==raw.numel() and len(retained)==32
        raw_bytes=sum(row['raw_bytes'] for row in report['blocks'])
        packed_bytes=sum(row['packed_bytes'] for row in report['blocks'])
        report.update(complete=True,actual_tokens=32212,raw_MLP_bytes=raw_bytes,packed_MLP_bytes=packed_bytes,
            storage_ratio=packed_bytes/raw_bytes,saved_bytes=raw_bytes-packed_bytes,
            sum_block_median_seconds={name:sum(row['median_seconds'][name] for row in report['blocks'])
                for name in ('raw_store','encode','decode')},
            whole_model_latency_or_storage_not_proved=True)
        assert torch.cuda.max_memory_allocated()<=cap and torch.cuda.max_memory_reserved()<=cap
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';raise
    finally:
        torch.utils.deterministic.fill_uninitialized_memory=incoming_fill
        report['incoming_fill_setting_restored']=torch.utils.deterministic.fill_uninitialized_memory==incoming_fill
        publish();signal.alarm(0)


if __name__=='__main__':main()
