"""Bounded geometry screen before capturing actual SFT projection inputs.

Keep actual checkpoint nibbles/scales and seeded BF16 inputs. This first cost
screen is a proxy, with fixed FP64/zero/outlier gates and two declared tiles;
it cannot admit a model or establish training quality/MFU.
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
    from . import large_sft_run as base
    from . import large_sft_token_pipeline_diagnostics as diagnostics
    from .large_sft_dense_linear_probe import POLICY,timed
except ImportError:
    import large_sft_run as base
    import large_sft_token_pipeline_diagnostics as diagnostics
    from large_sft_dense_linear_probe import POLICY,timed


def validate_plan(plan):
    assert plan['devices']==[3,0] and plan['worker_seconds']==120 and plan['GPU_cap_bytes']==6*2**30
    assert plan['host_bound_GiB']==8 and plan['policy']==POLICY and plan['updates']==0 and plan['seed']==7
    assert plan['tiles']==[[64,128,32],[128,128,64]] and plan['cases']==['gate_up','down']
    assert plan['rows']==1024 and plan['FP64_rows']==[0,1,127,128,511,1023]
    assert plan['minimum_forward_speedup']==1.10 and plan['minimum_decoder_speedup']==1.05
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return diagnostics.verify_checkpoint(plan['checkpoint_identity'])


def acceptable(row):
    return row['finite'] and row['relative_L2']<=POLICY['relative_L2_max'] and row['max_representation_excess_over_RMS']<=POLICY['representation_excess_over_RMS_max'] and row['significant_outlier_count']==0


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=base.read(args.plan);checkpoint=validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s column-W4 geometry screen')));signal.alarm(120)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'
    import torch
    from safetensors import safe_open
    try:
        from . import large_sft_column_W4 as candidate,large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_column_W4 as candidate,large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    assert not torch.cuda.is_initialized();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    flags=torch.backends.cuda.matmul;flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    original=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','column_W4_original_effective_weight')
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(schema='large_sft_column_W4_geometry_operation_v1',complete=False,passed=False,cases=[],
        policy=POLICY,source_sha256=plan['source_sha256'],checkpoint=checkpoint,
        actual_model_projection_inputs=False,actual_SFT_FLOPs_credited=0,model_admitted=False,
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_CPU_RSS_bytes']<=8*2**30;base.write(args.output/'result.json',report)
    try:
        for card in plan['devices']:
            torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(6*2**30/props.total_memory,card)
            # Separate original modules retain the no-CPU-mirror single-device invariant.
            native=base.load(base.ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py',f'column_W4_native_card{card}')
            native.disable_native_marlin_cpu_mirror();indices=decoder.tables(torch,device)
            for kind in plan['cases']:
                stems=tuple('model.language_model.layers.47.mlp.'+s for s in (('gate_proj','up_proj') if kind=='gate_up' else ('down_proj',)))
                with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
                    raw=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in stems]).to(device)
                    scales=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in stems]).to(device)
                n,k8=raw.shape;k=k8*8
                packed,column_scales=candidate.pack(raw,scales);weight=original.decode_weight(raw,scales)
                decoded=candidate.decode(packed,column_scales)
                assert torch.equal(decoded.view(torch.int16),weight.view(torch.int16)),'Column pack changed represented BF16 weight words'
                del decoded
                descriptor=native.make_native_marlin_spec(native.BASE,stems[0],(n,k))
                descriptor.update(group_stems=stems,group_shape=(n,k),output_slice=(0,n))
                torch.manual_seed(7);inputs=torch.randn((1024,k),device=device,dtype=torch.bfloat16)
                native_operation=lambda:native._native_forward(inputs,descriptor)
                native_output=native_operation();selected=plan['FP64_rows'];reference=inputs[selected].double()@weight.double().T
                native_check=metrics.metric(torch,native_output[selected],reference);assert acceptable(native_check),'Original native FP64 gate'
                del native_output
                row=dict(physical_gpu=card,kind=kind,shape=[1024,n,k],actual_model_projection_inputs=False,
                    all_BF16_weight_words_exact=True,native_FP64=native_check,tiles=[])
                report['cases'].append(row);publish()
                for tile in plan['tiles']:
                    operation=lambda:candidate.matmul(inputs,packed,column_scales,tile=tile)
                    value=operation();check=metrics.metric(torch,value[selected],reference);del value
                    zero=candidate.matmul(torch.zeros_like(inputs),packed,column_scales,tile=tile)
                    zero_exact=not bool(zero.count_nonzero());del zero
                    numeric=acceptable(check) and zero_exact
                    entry=dict(tile=tile,FP64=check,exact_zero=zero_exact,numerical_passed=numeric)
                    row['tiles'].append(entry);publish();assert numeric,'Original fixed FP64/zero/outlier gate'
                    measurements={'native':[],'candidate':[]}
                    operations=dict(native=native_operation,candidate=operation)
                    for rotation in range(3):
                        for name in (('native','candidate') if rotation%2==0 else ('candidate','native')):
                            measurements[name].append(timed(torch,operations[name]))
                    medians={name:statistics.median(x['median_seconds'] for x in values) for name,values in measurements.items()}
                    entry.update(timings=measurements,median_seconds=medians,speedup=medians['native']/medians['candidate']);publish()
                row['best_forward_speedup']=max(x['speedup'] for x in row['tiles'])
                if row['best_forward_speedup']<plan['minimum_forward_speedup']:
                    report.update(rejected_for_cost=True,decision='Stop proxy before actual-input captures, owner binding or model.');publish();return
                q,s=native._native_prepared(descriptor,device)
                operations=dict(native=lambda:decoder.decode(q,s,indices,n=n,k=k,group_n=n),candidate=lambda:candidate.decode(packed,column_scales))
                medians={name:timed(torch,op) for name,op in operations.items()}
                row.update(decoder_timings=medians,decoder_speedup=medians['native']['median_seconds']/medians['candidate']['median_seconds'])
                if row['decoder_speedup']<plan['minimum_decoder_speedup']:
                    report.update(rejected_for_cost=True,decision='Keep prepared-only native decoder; no actual-input/model admission.');publish();return
                native.clear_native_marlin_gpu_cache();del inputs,raw,scales,packed,column_scales,weight,reference,q,s
                gc.collect();torch.cuda.empty_cache();publish()
            del indices,native;gc.collect();torch.cuda.empty_cache()
        assert len(report['cases'])==4 and diagnostics.verify_checkpoint(plan['checkpoint_identity'])==checkpoint
        report.update(complete=True,passed=True,only_actual_input_capture_proposal_allowed=True);publish()
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:
        report['peak_Torch_reserved_bytes']={str(card):torch.cuda.max_memory_reserved(card) for card in plan['devices']}
        assert all(x<=6*2**30 for x in report['peak_Torch_reserved_bytes'].values());publish();signal.alarm(0)


if __name__=='__main__':main()
