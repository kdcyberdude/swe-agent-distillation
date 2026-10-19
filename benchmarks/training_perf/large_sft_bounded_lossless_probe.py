"""Bounded lossless-codec proof on all32 retained actual MLP records.

All BF16 bit patterns, explicit overflow/guard storage and actual natural-tail
records precede balanced batch timings. No model integration or MFU claim.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_bounded_lossless as candidate
    from . import large_sft_MLP_lossless_cache_probe as actual
except ImportError:
    import large_sft_bounded_lossless as candidate
    import large_sft_MLP_lossless_cache_probe as actual

native=candidate.native


def validate_plan(plan):
    assert plan['mode']=='bounded_lossless_MLP' and plan['updates']==0 and plan['worker_seconds']==180
    assert plan['GPU_cap_bytes']==12*2**30 and plan['rank_host_cap_bytes']==3*2**30
    assert plan['measured_batches_per_arm']==3 and len(plan['capacities'])==32
    ref=plan['retained_native_codec_result'];assert actual.base.sha(ref['path'])==ref['sha256']
    old=actual.base.read(ref['path']);assert old['complete'] and len(old['blocks'])==32
    for index,(row,capacity) in enumerate(zip(old['blocks'],plan['capacities'])):
        assert row['index']==index and row['tokens']==(1024 if index<31 else 468)
        assert row['full_BF16_bits_equal'] and row['input_unmutated']
        assert capacity==candidate.warm_capacity(row['escaped_blocks'],row['tokens']*48384//native.BLOCK)
    return actual.records(plan)


def run(plan,output):
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    pairs=validate_plan(plan);output.mkdir(parents=True,exist_ok=True);output=output/f'rank{rank}';output.mkdir(exist_ok=False)
    began=time.monotonic()
    report=dict(schema='large_sft_bounded_lossless_rank_v1',rank=rank,passed=False,checks=[],timings=[],
        source_sha256=plan['source_sha256'],scope=__doc__,model_integrated=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second bounded codec proof')))
    signal.alarm(plan['worker_seconds'])
    try:
        import torch
        from safetensors.torch import save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        torch.use_deterministic_algorithms(True,warn_only=False)
        props=torch.cuda.get_device_properties(rank);device=torch.device('cuda',rank)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,rank)
        report['runtime_uuid']=str(props.uuid)
        def compare(name,value,restored):
            equal=torch.equal(value.view(torch.int16),restored.view(torch.int16))
            if not equal:
                path=output/'first_difference.safetensors';save_file(dict(expected=value.cpu().contiguous(),actual=restored.cpu().contiguous()),str(path))
                report['first_difference']=dict(path=str(path),sha256=actual.base.sha(path));publish()
            assert equal,name
            return dict(case=name,elements=value.numel(),all_BF16_bits_equal=True,input_version=value._version)
        all_bits=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        generator=torch.Generator(device=device).manual_seed(7)
        patterns=(('all65536_bits',all_bits),('shuffled_all65536_bits',all_bits[torch.randperm(65536,device=device,generator=generator)]),
                  ('zeros',torch.zeros_like(all_bits)))
        for name,value in patterns:
            version=value._version;old,meta=native.encode(torch,value);group=candidate.Group(torch,device)
            packed,new=group.encode(value,candidate.warm_capacity(meta['escaped_blocks'],value.numel()//native.BLOCK));group.check()
            restored=candidate.decode(torch,packed,new)
            row=compare(name,value,restored);assert value._version==version
            row.update(input_unmutated=True,capacity=new['reserved_escape_blocks']);report['checks'].append(row)
            del old,meta,group,packed,new,restored
        del patterns,all_bits,value
        class Guarded:
            def __init__(self):self.allocations=[]
            def __getattr__(self,name):return getattr(torch,name)
            def empty(self,size,**kwargs):
                if kwargs.get('dtype')!=torch.uint8:return torch.empty(size,**kwargs)
                guard=36864;root=torch.full((size+2*guard,),165,**kwargs)
                self.allocations.append((root,guard,size));return root[guard:guard+size]
        proxy=Guarded();bits=((torch.arange(65536,device=device,dtype=torch.int32)&1)*32640).to(torch.int16)
        value=bits.view(torch.bfloat16);group=candidate.Group(proxy,device);packed,meta=group.encode(value,0)
        try:group.check()
        except RuntimeError as error:assert str(error)=='Lossless record escape capacity exceeded'
        else:raise AssertionError('Overflow accepted')
        try:candidate.decode(proxy,packed,meta)
        except AssertionError:pass
        else:raise AssertionError('Unvalidated overflow record decoded')
        for root,guard,size in proxy.allocations:
            assert bool((root[:guard]==165).all()) and bool((root[guard+size:]==165).all()),'Escape write crossed declared storage'
        report['overflow_proof']=dict(capacity=0,escaped_blocks=512,rejected_before_decode=True,all_guard_bytes_unchanged=True,
            guard_bytes_per_side=36864,pattern='alternating represented BF16 exponent0/255',group_state=group.state)
        del proxy,bits,value,group,packed,meta,root
        values=[]
        for index,(gateup,down) in enumerate(pairs):
            cpu=actual.load_block(torch,gateup,down,index);value=cpu.to(device);del cpu
            version=value._version;old,metadata=native.encode(torch,value)
            assert candidate.warm_capacity(metadata['escaped_blocks'],value.numel()//native.BLOCK)==plan['capacities'][index]
            group=candidate.Group(torch,device);packed,new=group.encode(value,plan['capacities'][index]);group.check()
            restored=candidate.decode(torch,packed,new);row=compare(f'actual_MLP_{index}',value,restored)
            assert value._version==version
            row.update(index=index,tokens=value.numel()//48384,input_unmutated=True,
                raw_bytes=value.numel()*2,native_bytes=old.numel(),bounded_bytes=packed.numel(),
                actual_escaped_blocks=metadata['escaped_blocks'],capacity=new['reserved_escape_blocks'])
            report['checks'].append(row);values.append(value)
            del old,metadata,group,packed,new,restored,value;publish()
        assert len(values)==32 and len(report['checks'])==35
        def batch(arm,warmup):
            torch.cuda.synchronize(rank);start=time.monotonic();retained=[]
            group=candidate.Group(torch,device) if arm=='bounded' else None
            for value,capacity in zip(values,plan['capacities']):
                retained.append(group.encode(value,capacity) if group else native.encode(torch,value))
            if group:group.check()
            for packed,meta in reversed(retained):
                restored=candidate.decode(torch,packed,meta) if group else native.decode(torch,packed,meta)
                del restored
            torch.cuda.synchronize(rank);elapsed=time.monotonic()-start
            row=dict(arm=arm,seconds=elapsed,records=32,retained_bytes=sum(p.numel() for p,_ in retained),
                size_or_overflow_scalar_reads=1 if group else 32,includes_final_CUDA_wait=True)
            del retained,group,packed,meta
            if not warmup:report['timings'].append(row)
            assert torch.cuda.max_memory_reserved(rank)<=plan['GPU_cap_bytes'];publish()
        for arm in ('native','bounded'):batch(arm,True)
        order=['native','bounded','bounded','native','native','bounded']
        for arm in (order if rank%2==0 else order[::-1]):batch(arm,False)
        del values
        report.update(passed=True,actual_records_32_and_natural_tail_exact=True,all65536_bit_patterns_exact=True,
            bounded_capacities_from_retained_independent_control=True,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(rank),end_to_end_memory_or_speed_qualified=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
