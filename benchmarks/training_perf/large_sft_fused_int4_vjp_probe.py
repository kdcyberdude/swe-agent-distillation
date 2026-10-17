"""Fixed FP64 and complete decode+input-VJP screen on retained SFT gradients.

Original int4 group32/BF16 scales decode to the original BF16 weights before
BF16 Tensor Core dots accumulate in FP32. No FP16, requantization or changed
model precision. Each declared tile is a distinct prospective variant. Stop a
variant at its first fixed numerical failure; prune after both primary matrix
geometries are clearly slower. No model, MFU or quality admission.
"""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_fused_int4_vjp as candidate
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_fused_int4_vjp as candidate
    import large_sft_dense_linear_probe as parent

base=parent.base


def run(plan,output):
    assert plan['policy']==parent.POLICY and plan['native_correspondence_relative_L2']==.002
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second fused int4 VJP bound')))
    signal.alarm(300);began=time.monotonic()
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from triton.runtime.errors import OutOfResources
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    decode=base.load(candidate.ORIGINAL,'fused_original_BF16_decode')
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_fused_int4_input_VJP_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],scope=__doc__,policy=plan['policy'],
        native_correspondence_relative_L2=.002,controls=[],variants=[],complete=False,
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def fixed(check):return check['finite'] and check['relative_L2']<=.005 and check['max_representation_excess_over_RMS']<=.02 and check['significant_outlier_count']==0
    actual_cases=[];dense_cases=[];dense_bytes={};shared=[]
    for index,path in enumerate(plan['captures']):
        capture=base.read(path);assert base.sha(capture['path'])==capture['sha256']
        spec=capture['spec'];assert '.mlp.' in spec['stem']
        stat=Path(spec['path']).stat()
        assert (stat.st_ino,stat.st_size,stat.st_mtime_ns)==tuple(spec['checkpoint_stat'][1:])
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==plan['checkpoint_stat']
        tensors=load_file(capture['path']);retained=tensors['incoming']
        assert retained.dtype==torch.bfloat16 and retained.ndim==2 and 0<retained.shape[0]<=1024
        with safe_open(spec['path'],framework='pt',device='cpu') as reader:
            packed=reader.get_tensor(spec['stem']+'.weight_packed').cuda()
            scales=reader.get_tensor(spec['stem']+'.weight_scale').cuda()
        weight=decode.decode_weight(packed,scales);assert list(weight.shape)==spec['shape']
        rms=float(retained.double().square().mean().sqrt());scale=rms if rms>0 else 1.
        cases=[('actual',retained)]
        for rows in (1024,468):
            cpu=torch.randn((rows,weight.shape[0]),generator=torch.Generator().manual_seed(713+index*2+rows),dtype=torch.bfloat16)*scale
            key=f'capture{index}_dense{rows}';dense_bytes[key]=cpu
            cases.append((f'dense{rows}',cpu))
        for kind,cpu in cases:
            incoming=cpu.contiguous().cuda();native=incoming@weight
            reference=incoming.double()@weight.double()
            checks=dict(native_FP64=metrics.metric(torch,native,reference))
            if kind=='actual':checks['original_returned_FP64']=metrics.metric(torch,tensors['native_gradient'].cuda(),reference)
            assert all(fixed(c) for c in checks.values()),'Fixed original control FP64 gate failed'
            timing_input=incoming.repeat((1024+incoming.shape[0]-1)//incoming.shape[0],1)[:1024].contiguous() if kind=='actual' else None
            item=dict(capture=str(path),capture_sha256=capture['sha256'],stem=spec['stem'],incoming=kind,
                shape=list(incoming.shape),checks=checks,passed=True)
            report['controls'].append(item)
            entry=dict(metadata=item,incoming=incoming,native=native,reference=reference,packed=packed,
                scales=scales,weight=weight,timing_input=timing_input)
            (actual_cases if kind=='actual' else dense_cases).append(entry)
            publish()
        shared.append((packed,scales,weight));del tensors,retained
    dense_path=output/'dense_inputs.safetensors';save_file(dense_bytes,str(dense_path))
    report['dense_inputs']=dict(path=str(dense_path),sha256=base.sha(dense_path),generator='CPU',seed_formula='713+2*capture_index+rows',scale='Original retained incoming BF16 RMS or1 for allzero')
    del dense_bytes
    cases=actual_cases+dense_cases
    for configuration in candidate.CONFIGURATIONS:
        row=dict(configuration=configuration,cases=[],passed=False)
        report['variants'].append(row);publish()
        speed=[]
        for item in cases:
            g,q,s,w=item['incoming'],item['packed'],item['scales'],item['weight']
            try:value=candidate.matmul(torch,g,q,s,configuration)
            except OutOfResources as error:
                row['resource_rejection']=str(error);publish();break
            check=metrics.metric(torch,value,item['reference'])
            correspondence=metrics.metric(torch,value,item['native'].double())
            passed=fixed(check) and correspondence['finite'] and correspondence['relative_L2']<=.002
            record=dict(stem=item['metadata']['stem'],incoming=item['metadata']['incoming'],shape=list(g.shape),
                comparison_FP64=check,native_correspondence=correspondence,passed=passed)
            row['cases'].append(record);publish();del value
            if not passed:break
            if item['timing_input'] is not None:
                timed_g=item['timing_input']
                zero=candidate.matmul(torch,torch.zeros_like(timed_g),q,s,configuration)
                record['zero_incoming_pass']=not bool(zero.count_nonzero());assert record['zero_incoming_pass']
                def native_decode():return timed_g@decode.decode_weight(q,s)
                timings=dict(native_cached=parent.timed(torch,lambda:timed_g@w),
                    native_decode=parent.timed(torch,native_decode),
                    candidate=parent.timed(torch,lambda:candidate.matmul(torch,timed_g,q,s,configuration)))
                gain=timings['native_decode']['median_seconds']/timings['candidate']['median_seconds']
                record.update(timing=timings,rows_for_timing=1024,repeated_rows_proxy=timed_g.shape!=g.shape,
                    complete_decode_VJP_speedup=gain)
                speed.append(gain);publish();del zero
                if len(speed)==2 and max(speed)<.8:
                    row['performance_rejection']='Both down and gate representative geometries are more than20percent slower';publish();break
        else:row['passed']=True
        publish()
    report.update(complete=True,passed_variants=sum(r['passed'] for r in report['variants']),
        decision='Operation-only: never integrate a failed tile; require useful complete decode/VJP speed and fresh matched native model gates.')
    publish();signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
