"""Two isolated allocator arms for actual token-cache host tensor sizes.

No model/GEMMs. Measure allocated pinned bytes and verify asynchronous copies
at the beginning/middle/end of both full-size caches. Keep all logs/results.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

SIZES=(32212*59136,32212*10752)
SETTING='pinned_max_round_threshold_mb:256'


def arm(output,selected):
    import torch
    from gpu_queue import UUIDS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2]
    assert (os.environ.get('PYTORCH_ALLOC_CONF')==SETTING)==(selected=='exact')
    torch.cuda.set_device(0);props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[2].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(2*2**30/props.total_memory)
    before=torch.cuda.memory.host_memory_stats()
    values=[torch.empty(size,dtype=torch.bfloat16,pin_memory=True) for size in SIZES]
    allocated=torch.cuda.memory.host_memory_stats()['allocated_bytes.current']-before['allocated_bytes.current']
    expected=sum(size*2 if selected=='exact' else 1<<(size*2-1).bit_length() for size in SIZES)
    assert allocated==expected,(selected,allocated,expected)
    checks=[];stream=torch.cuda.Stream()
    for index,value in enumerate(values):
        assert value.is_pinned()
        count=2**19
        bits=(torch.arange(count,dtype=torch.int32)*37+index).to(torch.int16)
        for offset in (0,(value.numel()//2//count)*count,value.numel()-count):
            target=value[offset:offset+count];target.view(torch.int16).copy_(bits)
            with torch.cuda.stream(stream):
                device=target.to('cuda',non_blocking=True)
                target.copy_(device,non_blocking=True)
                done=torch.cuda.Event();done.record()
            stream.synchronize()
            same=torch.equal(target.view(torch.int16),bits)
            checks.append(dict(cache=index,offset=offset,all_sampled_BF16_bits=same,event_joined=done.query()))
            assert same and done.query()
    report=dict(arm=selected,passed=True,requested_bytes=sum(size*2 for size in SIZES),
        pinned_allocated_bytes=allocated,expected_allocator_bytes=expected,checks=checks,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        allocator_settings=torch._C._accelerator_getAllocatorSettings(),torch_version=torch.__version__,
        torch_git_version=torch.version.git_version,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope=__doc__,MFU_qualified=False,training_quality_qualified=False)
    (output/(selected+'.json')).write_text(json.dumps(report,indent=2)+'\n')


def run(output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    output.mkdir(parents=True,exist_ok=False);reports=[]
    for selected in ('default','exact'):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':UUIDS[2]}
        for name in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF'):env.pop(name,None)
        if selected=='exact':env['PYTORCH_ALLOC_CONF']=SETTING
        with (output/(selected+'.log')).open('x') as log:
            subprocess.run([sys.executable,__file__,'--arm',selected,'--output',str(output)],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
        reports.append(json.loads((output/(selected+'.json')).read_text()))
    assert reports[0]['pinned_allocated_bytes']>reports[1]['pinned_allocated_bytes']
    total=sum(size*2 for size in (SIZES[0],)*50+(SIZES[1],)*10)
    rounded=50*(1<<(SIZES[0]*2-1).bit_length())+10*(1<<(SIZES[1]*2-1).bit_length())
    (output/'result.json').write_text(json.dumps(dict(schema='large_sft_pinned_round_threshold_v1',
        passed=True,complete=True,arms=reports,setting=SETTING,
        full_pipeline_requested_cache_bytes=total,full_pipeline_default_rounded_cache_bytes=rounded,
        avoided_cache_rounding_bytes=rounded-total,scope=__doc__,MFU_qualified=False,
        training_quality_qualified=False),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--arm',choices=('default','exact'))
    args=parser.parse_args()
    if args.arm:arm(args.output,args.arm)
    else:run(args.output)
