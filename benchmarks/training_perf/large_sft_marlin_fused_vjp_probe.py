"""Bounded actual-MLP-gradient FP64 and decode-plus-GEMM operation screen.

Use four retained native warmup captures on both GPU types, plus explicitly
labeled repeated-row1024 geometry proxies. Keep original BF16 represented
weights, FP32 accumulation and fixed FP64/zero/outlier gates. No model binding.
"""
import argparse
import gc
import os
from pathlib import Path
import resource
import signal
import statistics
import time

try:
    from . import large_sft_run as base
    from .large_sft_dense_linear_probe import POLICY,timed
except ImportError:
    import large_sft_run as base
    from large_sft_dense_linear_probe import POLICY,timed


def accurate(checks):
    return all(row['finite'] and row['relative_L2']<=POLICY['relative_L2_max']
        and row['max_representation_excess_over_RMS']<=POLICY['representation_excess_over_RMS_max']
        and row['significant_outlier_count']==0 for row in checks.values())


def validate_plan(plan):
    assert plan['devices']==[3,0] and plan['worker_seconds']==180 and plan['GPU_cap_bytes']==6*2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0 and plan['policy']==POLICY
    assert plan['rows']==[468,1024] and plan['minimum_shortlist_speedup']==1.05
    assert len(plan['captures'])==4
    identities=set()
    for record in plan['captures']:
        assert base.sha(record['path'])==record['sha256'];capture=base.read(record['path']);spec=capture['spec']
        assert capture['weight_and_incoming_representation']=='original_BF16' and capture['original_leased_backward_result_unchanged']
        assert capture['selected_rows']==[0,468] and capture['original_shape']==[1,468,21504]
        assert spec['layer'] in (58,59) and spec['shape']==[21504,5376] and spec['group_shape']==[43008,5376]
        kind=spec['stem'].rsplit('.',1)[-1];assert kind in ('gate_proj','up_proj')
        assert spec['output_slice']==([0,21504] if kind=='gate_proj' else [21504,43008])
        assert spec['group_stems']==[f'model.language_model.layers.{spec["layer"]}.mlp.{name}' for name in ('gate_proj','up_proj')]
        stat=Path(spec['path']).stat();assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==spec['checkpoint_stat']
        assert base.sha(capture['path'])==capture['sha256']
        identities.add((spec['layer'],kind))
    assert len(identities)==4
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(base.read(args.plan))
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s fused prepared VJP screen')))
    signal.alarm(plan['worker_seconds']);started=time.monotonic()
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils
    try:
        from . import large_sft_marlin_fused_vjp as fused,large_sft_marlin_weight_decode_v3 as decoder
        from . import large_sft_bf16_linear as mm,large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_marlin_fused_vjp as fused,large_sft_marlin_weight_decode_v3 as decoder
        import large_sft_bf16_linear as mm,large_sft_rmsnorm_oracle as metrics
    raw=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','fused_VJP_original_BF16_weight')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_fused_prepared_VJP_operation_v1',complete=False,passed=False,cases=[],
        policy=POLICY,source_sha256=plan['source_sha256'],updates=0,actual_SFT_FLOPs_credited=0,
        owner_or_model_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-started,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_host_RSS_bytes']<=plan['host_bound_GiB']*2**30
        base.write(args.output/'result.json',report)
    try:
        for card in plan['devices']:
            torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,card)
            indices=decoder.tables(torch,device)
            for record in plan['captures']:
                capture=base.read(record['path']);spec=capture['spec'];tensors=load_file(capture['path'])
                original=tensors['native_gradient'].to(device);captured=tensors['incoming'].to(device)
                assert captured.shape==(468,21504) and captured.dtype==original.dtype==torch.bfloat16
                with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                    q=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in spec['group_stems']]).to(device)
                    s=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in spec['group_stems']]).to(device)
                packed=ops.gptq_marlin_repack(q.T.contiguous(),size_k=5376,size_n=43008,num_bits=4,is_a_8bit=False)
                scales=marlin_utils.marlin_permute_scales(s.T.contiguous(),5376,43008,32,is_a_8bit=False)
                offset=spec['output_slice'][0]
                options=dict(n=21504,k=5376,group_n=43008,offset=offset)
                weight=decoder.decode(packed,scales,indices,**options)
                source_weight=raw.decode_weight(q,s)[offset:offset+21504]
                assert torch.equal(weight.view(torch.int16),source_weight.view(torch.int16)),'Original represented BF16 weights changed'
                del source_weight,q,s
                for rows in plan['rows']:
                    incoming=captured if rows==468 else captured.repeat((3,1))[:1024].contiguous()
                    current=lambda value: mm.matmul(torch,incoming,value,None,tile=(64,128,32)) if card==3 else incoming.matmul(value)
                    operations=dict(cached_current_VJP=lambda:current(weight),
                        decode_plus_current_VJP=lambda:current(decoder.decode(packed,scales,indices,**options)),
                        fused_prepared_VJP=lambda:fused.matmul(incoming,packed,scales,indices,**options))
                    reference=incoming.double()@weight.double()
                    actual=operations['fused_prepared_VJP']();control=operations['cached_current_VJP']()
                    checks={name:metrics.metric(torch,value,reference) for name,value in [('fused_FP64',actual),('current_FP64',control)]}
                    if rows==468:checks['original_captured_FP64']=metrics.metric(torch,original,reference)
                    zero=fused.matmul(torch.zeros_like(incoming),packed,scales,indices,**options)
                    zero_pass=not bool(zero.count_nonzero());passed=accurate(checks) and zero_pass
                    row=dict(physical_gpu=card,capture=record,stem=spec['stem'],shape=[rows,21504,5376],offset=offset,
                        repeated_rows_geometry_proxy=rows==1024,all_tested_coordinates_checked=True,all_BF16_weight_words_exact=True,
                        checks=checks,zero_incoming_pass=zero_pass,numerical_passed=passed,passed=passed)
                    report['cases'].append(row);publish()
                    if not passed:
                        path=args.output/'first_numerical_difference.safetensors'
                        save_file(dict(fused=actual.cpu().contiguous(),current=control.cpu().contiguous(),FP64=reference.cpu().contiguous()),str(path))
                        row['failure_tensors']=dict(path=str(path),sha256=base.sha(path));publish()
                        raise AssertionError('Original full-coordinate FP64/zero/outlier gate')
                    del actual,control,reference,zero
                    timings={name:[] for name in operations};names=list(operations)
                    for rotation in range(3):
                        for name in names[rotation:]+names[:rotation]:timings[name].append(timed(torch,operations[name]))
                    medians={name:statistics.median(t['median_seconds'] for t in records) for name,records in timings.items()}
                    row.update(timing=timings,median_seconds=medians,
                        decode_plus_current_over_fused=medians['decode_plus_current_VJP']/medians['fused_prepared_VJP'],
                        peak_Torch_reserved_bytes=torch.cuda.max_memory_reserved(card))
                    assert row['peak_Torch_reserved_bytes']<=plan['GPU_cap_bytes'];publish()
                    if row['decode_plus_current_over_fused']<1/1.10:
                        report.update(stopped_early_for_clear_cost_regression=True,rejected=True);publish();return
                    del incoming,operations,current
                del captured,original,tensors,packed,scales,weight
                gc.collect();torch.cuda.empty_cache()
            del indices;gc.collect();torch.cuda.empty_cache()
        assert len(report['cases'])==16
        report.update(complete=True,passed=all(r['numerical_passed'] for r in report['cases']),
            shortlisted_GPU_types=[card for card in plan['devices'] if all(r['decode_plus_current_over_fused']>=1.05 for r in report['cases'] if r['physical_gpu']==card)])
        publish()
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0)


if __name__=='__main__':main()
