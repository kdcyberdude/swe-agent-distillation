"""Static-stage prepared-cache bytes, native VJPs and capacity envelope.

Original QAT meta factory/selector/RawOwner and original OwnerFixedBase class.
Synthetic represented inputs are shared across matching geometries and retained.
Capacity placeholders account for full natural32212 KV/statistics/rings, selected
MLP caches and5GiB workspace; they are not model execution or useful FLOPs.
No training, pipeline timing, MFU or training-quality admission.
"""
import argparse
from pathlib import Path
import os
import signal
import statistics
import sys
import time

try:
    from . import large_sft_stage_prepared as candidate
    from . import large_sft_run as base
    from . import large_sft_softmax_stats_cache as ownership
except ImportError:
    import large_sft_stage_prepared as candidate
    import large_sft_run as base
    import large_sft_softmax_stats_cache as ownership


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second static-stage screen')))
    signal.alarm(300);began=time.monotonic()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    from safetensors.torch import save_file
    import qat_bf16_recomputed_policy_v1 as factory
    import qat_actor_native_marlin_linear_v4 as native
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    cap=(28 if card==5 else 23)*2**30
    torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)
    native.disable_native_marlin_cpu_mirror()
    policy=native.select_native_marlin_base(factory.make_policy(native.BASE),native.BASE)
    original=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','stage_original_raw_owner')
    decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','stage_original_decode')
    owner=original.RawOwner(torch,native,decode.decode_weight,original.checkpoint_raw_loader,
        torch.device('cuda',0),4*2**30,root_admitted=True)
    registration=original.install_into_meta_policy(policy,owner)
    layers=tuple(range(*plan['stage_bounds']))
    specs=[dict(module._actor_native_marlin_spec) for module,_,_,_ in registration.entries
        if module._actor_native_marlin_spec['layer'] in layers]
    assert len({s['stem'] for s in specs})==len(specs)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_static_stage_prepared_probe_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],stage_layers=layers,
        scope=__doc__,cases=[],complete=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)
        base.write(output/'result.json',report)
    generator=torch.Generator(device='cpu').manual_seed(713)
    inputs={width:torch.randn((1,1024,width),generator=generator,dtype=torch.bfloat16)*.01
        for width in sorted({s['shape'][1] for s in specs})}
    incoming={width:torch.randn((1,1024,width),generator=generator,dtype=torch.bfloat16)*.001
        for width in sorted({s['shape'][0] for s in specs})}
    input_path=output/'represented_inputs.safetensors'
    save_file({**{f'input_{w}':v for w,v in inputs.items()},**{f'incoming_{w}':v for w,v in incoming.items()}},str(input_path))
    report['represented_inputs']=dict(path=str(input_path),sha256=base.sha(input_path),seed=713,generator='CPU')
    inputs={w:v.cuda() for w,v in inputs.items()};incoming={w:v.cuda() for w,v in incoming.items()}
    expected={s['stem']:native._native_forward(inputs[s['shape'][1]],s).cpu() for s in specs}
    reference_path=output/'native_forward_reference.safetensors';save_file(expected,str(reference_path))
    report['native_forward_reference']=dict(path=str(reference_path),sha256=base.sha(reference_path))
    function=original.owner_function(owner)
    placeholders=[];total=32212;inventory=[]
    for layer in layers:
        global_layer=layer%6==5
        kv=(8192 if global_layer else 16384)*total
        derivatives=16384*total if global_layer else 32768*2048
        stats=ownership.planes(total)*4*8*256*2*4 if global_layer else 3*32*total*4
        size=kv+derivatives+stats
        placeholders.append(torch.empty(size,device='cuda',dtype=torch.uint8).zero_())
        inventory.append(dict(layer=layer,KV_bytes=kv,prefix_gradient_or_ring_bytes=derivatives,statistics_bytes=stats))
    mlp_bytes=len(plan['GPU_cached_layers'])*2*(43008+5376)*total
    assert set(plan['GPU_cached_layers'])<=set(layers)
    placeholders.append(torch.empty(mlp_bytes,device='cuda',dtype=torch.uint8).zero_())
    placeholders.append(torch.empty(5*2**30,device='cuda',dtype=torch.uint8).zero_())
    report.update(capacity_inventory=inventory,GPU_MLP_cache_placeholder_bytes=mlp_bytes,
        workspace_placeholder_bytes=5*2**30,capacity_is_placeholder_not_model=True)
    publish()
    with candidate.binding(owner,layers,4*2**30,enabled=True) as cache:
        for s in specs:native._native_forward(inputs[s['shape'][1]],s)
        misses=cache.misses;repacks=native.cache_readout()['native_repack_calls'];raw_misses=owner.raw_misses
        for s in reversed(specs):
            native.clear_native_marlin_gpu_cache()  # Current norm retirement does this too.
            x=inputs[s['shape'][1]].detach().requires_grad_()
            value=function.apply(x,s);reference=expected[s['stem']].cuda()
            y_bits=torch.equal(value.view(torch.int16),reference.view(torch.int16))
            go=incoming[s['shape'][0]]
            actual,=torch.autograd.grad(value,x,go)
            q,scales=owner.raw(s,s['stem']);weight=owner.decode_weight(q,scales)
            expected_dx=go.reshape(-1,weight.shape[0]).matmul(weight).reshape_as(x)
            dx_bits=torch.equal(actual.view(torch.int16),expected_dx.view(torch.int16))
            del value,reference,actual,weight,expected_dx,x
            samples=[]
            for _ in range(3):
                start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record();weight=owner.decode_weight(q,scales);stop.record();stop.synchronize()
                samples.append(start.elapsed_time(stop)/1000);del weight
            row=dict(stem=s['stem'],shape=s['shape'],native_forward_bytes=y_bits,native_input_VJP_bytes=dx_bits,
                decode_seconds=samples,median_decode_seconds=statistics.median(samples),passed=y_bits and dx_bits)
            report['cases'].append(row);publish();assert row['passed']
        assert cache.misses==misses and native.cache_readout()['native_repack_calls']==repacks
        assert owner.raw_misses==raw_misses
        report.update(prepared_cache=cache.report(),raw_bytes=owner.raw_bytes,
            no_repacking_or_raw_reload_during_cached_cycle=True,
            decode_per_stage_visit_seconds=sum(r['median_decode_seconds'] for r in report['cases']),
            decoded_weights_retained=False)
        assert torch.cuda.max_memory_allocated()<=cap and torch.cuda.max_memory_reserved()<=cap
    assert cache.closed and native._native_prepared==owner.prepared
    registration.restore_meta()
    report.update(complete=True,passed=True,original_meta_registration_restored=True,
        streams_joined=True,prepared_refs_released=True)
    publish();signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
