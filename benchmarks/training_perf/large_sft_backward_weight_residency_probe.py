"""Paired rotating-weight cost and exactness proof for BF16 residency.

Register the retained operation descriptors on the original RawOwner, without
constructing a policy. Both arms keep identical prepared/resident allocations.
Native decodes each call; candidate reuses the exact decoded tensor. The13-case
rotation exceeds L2. Repeated incoming rows are proxies, with zero SFT credit.
"""
import argparse
import gc
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time

try:
    from . import large_sft_backward_weight_residency as candidate
    from . import large_sft_BF16_row_batch_probe as parent
except ImportError:
    import large_sft_backward_weight_residency as candidate
    import large_sft_BF16_row_batch_probe as parent

base=parent.base


def canonical_spec(capture,checkpoint):
    spec=dict(capture['spec'])
    assert spec['path']==checkpoint['path'] and spec['checkpoint_stat'][1:]==checkpoint['stat'][1:]
    for name in ('shape','group_stems','group_shape','output_slice'):spec[name]=tuple(spec[name])
    spec['checkpoint_stat']=tuple(checkpoint['stat'])
    return spec


def inventory(captures):
    stems={};groups={}
    for capture in captures:
        spec=capture['spec'];stem=spec['stem'];n,k=spec['shape']
        assert stem not in stems and spec['output_slice'][1]-spec['output_slice'][0]==n
        stems[stem]=[n,k]
        key=spec['path'],tuple(spec['group_stems']),tuple(spec['group_shape'])
        groups[key]=spec['group_shape'][0]*k*9//16
    assert len(stems)==13
    for capture in captures:
        spec=capture['spec'];group=spec['group_stems']
        assert all(stems[s][1]==spec['shape'][1] for s in group)
        assert sum(stems[s][0] for s in group)==spec['group_shape'][0]
    return dict(dense_bytes=sum(n*k*2 for n,k in stems.values()),prepared_bytes=sum(groups.values()),stems=stems)


def validate_plan(plan):
    assert plan['devices']==[3,0] and plan['worker_seconds']==180
    assert plan['GPU_cap_bytes']==8*2**30 and plan['host_bound_GiB']==8 and plan['updates']==0
    assert plan['rows']==1024 and len(plan['captures'])==13
    assert plan['timing_rotations']==7 and plan['sweeps_per_sample']==8
    assert plan['policy']==parent.gates.parent.POLICY
    assert plan['working_set']['dense_bytes']>2**30 and plan['working_set']['dense_bytes']<3*2**30
    assert plan['working_set']['prepared_bytes']<2**30
    assert parent.prepare.identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    candidate.parent.validate_operation(plan['native_decoder_operation'])
    proof=base.read(plan['retained_arithmetic_control']['path'])
    assert base.sha(plan['retained_arithmetic_control']['path'])==plan['retained_arithmetic_control']['sha256']
    assert proof['complete'] and proof['all26_cases_completed']
    assert proof['original_fixed_FP64_zero_and_all_BF16_weight_words_passed_for_all_tested_cases']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def measure(torch,cache,cases,*,resident,sweeps,events):
    assert len(events)==sweeps*len(cases)+1
    began=time.monotonic();position=0
    for _ in range(sweeps):
        for spec,incoming in cases:
            events[position].record();position+=1
            weight=cache.decode(spec) if resident else candidate.parent.Cache.decode(cache,spec)
            value=cache.matmul(torch,incoming,weight,spec)
            del weight
    events[-1].record();events[-1].synchronize()
    wall=time.monotonic()-began
    spans=[a.elapsed_time(b)/1000 for a,b in zip(events,events[1:])]
    return dict(wall_seconds=wall,total_CUDA_seconds=events[0].elapsed_time(events[-1])/1000,
        per_case_seconds=[sum(spans[i::len(cases)])/sweeps for i in range(len(cases))])


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    native.disable_native_marlin_cpu_mirror()
    owned=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','resident_cost_original_owner')
    original=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','resident_cost_original_decode')
    captures=[base.read(p) for p in plan['captures']]
    assert inventory(captures)==plan['working_set']
    specs=[canonical_spec(c,plan['checkpoint_identity']) for c in captures]
    header=native.checkpoint_header(plan['checkpoint_identity']['path'])
    for spec in specs:
        n,k=spec['shape'];stem=spec['stem']
        assert header[stem+'.weight_packed']['shape']==[n,k//8]
        assert header[stem+'.weight_scale']['shape']==[n,k//32]
    output.mkdir(parents=True,exist_ok=False);began=time.monotonic();cache=None
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s rotating decoded-weight residency proof')));signal.alarm(180)
    report=dict(schema='large_sft_backward_weight_residency_operation_v2',devices=[],complete=False,passed=False,
        source_sha256=plan['source_sha256'],working_set=plan['working_set'],policy=plan['policy'],
        scope=__doc__,actual_SFT_FLOPs_credited=0,model_admitted=False,MFU_qualified=False,training_quality_qualified=False,
        Torch_version=torch.__version__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_GPU_reserved_bytes={str(card):torch.cuda.max_memory_reserved(card) for card in plan['devices']})
        assert report['peak_CPU_RSS_bytes']<=8*2**30 and all(v<=8*2**30 for v in report['peak_GPU_reserved_bytes'].values())
        base.write(output/'result.json',report)
    try:
        for card in plan['devices']:
            torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,card)
            owner=owned.RawOwner(torch,native,original.decode_weight,owned.checkpoint_raw_loader,device,4*2**30,root_admitted=True)
            owner.shapes={(spec['path'],spec['stem']):tuple(spec['shape']) for spec in specs}
            owner.descriptors={(spec['path'],spec['stem']):tuple(sorted(spec.items())) for spec in specs}
            owner.active=True;native._native_prepared=owner.prepared
            cache=candidate.Cache(owner,[58,59],4*2**30,card,selected_stems=list(plan['working_set']['stems']),
                resident_cap_bytes=plan['working_set']['dense_bytes'])
            native._native_prepared=cache
            row=dict(physical_gpu=card,runtime_uuid=str(props.uuid),cases=[],timings=[],complete=False)
            report['devices'].append(row);cases=[]
            for path,capture,spec in zip(plan['captures'],captures,specs):
                assert base.sha(capture['path'])==capture['sha256']
                retained=load_file(capture['path']);incoming=parent.repeated(retained['incoming'],1024).to(device)
                assert incoming.dtype==torch.bfloat16 and incoming.shape==(1024,spec['shape'][0])
                weight=cache.decode(spec);control=candidate.parent.Cache.decode(cache,spec)
                assert torch.equal(weight.view(torch.int16),control.view(torch.int16))
                actual=cache.matmul(torch,incoming,cache.decode(spec),spec)
                reference=cache.matmul(torch,incoming,control,spec)
                assert torch.equal(actual.view(torch.int16),reference.view(torch.int16))
                cases.append((spec,incoming))
                row['cases'].append(dict(capture=path,stem=spec['stem'],layer=spec['layer'],shape=spec['shape'],
                    all_weight_words_exact_before_timing=True,all_output_words_exact_before_timing=True))
                del retained,weight,control,actual,reference
            assert cache.resident_bytes==plan['working_set']['dense_bytes'] and cache.bytes==plan['working_set']['prepared_bytes']
            for _ in range(2):
                for spec,incoming in cases:
                    value=cache.matmul(torch,incoming,cache.decode(spec),spec)
                    value=cache.matmul(torch,incoming,candidate.parent.Cache.decode(cache,spec),spec)
            del value;torch.cuda.synchronize(card)
            events=[torch.cuda.Event(enable_timing=True) for _ in range(8*13+1)]
            for event in events:event.record()
            events[-1].synchronize()
            for rotation in range(7):
                for resident in ((False,True) if rotation%2==0 else (True,False)):
                    sample=measure(torch,cache,cases,resident=resident,sweeps=8,events=events)
                    row['timings'].append(dict(rotation=rotation,resident=resident,**sample))
            for entry,(spec,incoming) in zip(row['cases'],cases):
                weight=cache.decode(spec);control=candidate.parent.Cache.decode(cache,spec)
                assert torch.equal(weight.view(torch.int16),control.view(torch.int16))
                assert torch.equal(cache.matmul(torch,incoming,weight,spec).view(torch.int16),cache.matmul(torch,incoming,control,spec).view(torch.int16))
                entry.update(all_weight_words_exact_after_timing=True,all_output_words_exact_after_timing=True)
                del weight,control
            row['median_seconds']={name:{mode:statistics.median(s[name] for s in row['timings'] if s['resident']==flag)
                for mode,flag in (('native',False),('resident',True))} for name in ('wall_seconds','total_CUDA_seconds')}
            for i,entry in enumerate(row['cases']):
                entry['median_seconds']={mode:statistics.median(s['per_case_seconds'][i] for s in row['timings'] if s['resident']==flag)
                    for mode,flag in (('native',False),('resident',True))}
                entry['speedup']=entry['median_seconds']['native']/entry['median_seconds']['resident']
            del cases,incoming,events,event
            torch.cuda.synchronize(card);cache.release_resident_after_join()
            native._native_prepared=cache.original;cache.values.clear();cache.bytes=0;cache.indices=None;cache.closed=True;cache.stats['restored']=True
            row.update(cache=cache.report(),raw_owner=dict(raw_peak_bytes=owner.raw_peak_bytes,raw_misses=owner.raw_misses),complete=True)
            assert not owner.raw_items and owner.raw_bytes==0 and not cache.resident
            owner.close();row['original_owner_closed']=not owner.active;cache=None
            gc.collect();torch.cuda.empty_cache();publish()
        report.update(complete=True,passed=True)
        validate_plan(plan);publish()
    except BaseException as error:
        if cache is not None:cache.failed=True;candidate.parent.parent.FAILED.append(cache)
        report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
