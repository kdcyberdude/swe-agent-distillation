"""Bounded source/metadata feasibility; no framework, tensor or raw-trace reads."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
OUT=HERE/'e2b-softmax-probability-retention-resume-20261008-feasibility-v1.json'
RESULTS=ROOT/'benchmarks/results/training_perf'


def read(path):
    path=Path(path);assert path.stat().st_size<=8*2**20
    return json.loads(path.read_text())


def pin(path):
    path=Path(path);assert path.stat().st_size<=8*2**20
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    began=time.monotonic();signal.alarm(110)
    assert sorted(os.sched_getaffinity(0))==[46] and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    current=RESULTS/'gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48'
    path=current/'worker/result.json';result=read(path);refs=[pin(path),pin(current/'receipt.json'),pin(__file__)]
    assert read(current/'receipt.json')['exit_code']==0
    lengths={};memory={}
    for rank,report in enumerate(result['per_rank']):
        assert report['rank']==rank and len(report['rows'])==49
        cap=(30 if rank in (0,1,5) else 23)*2**30;rows=[]
        for batch in range(6):
            matches=[r for r in report['rows'] if r['batch_index']==batch]
            T=matches[0]['input_tokens'];assert 7168<T<=8192 and all(r['input_tokens']==T for r in matches)
            p32=4*8*T*T;p16=2*8*T*T
            allocated=max(r['peak_allocated_bytes'] for r in matches);reserved=max(r['peak_reserved_bytes'] for r in matches)
            rows.append(dict(batch=batch,tokens=T,P32_bytes=p32,P16_bytes=p16,
                baseline_max_allocated_bytes=allocated,baseline_max_reserved_bytes=reserved,
                allocated_headroom_bytes=cap-allocated,reserved_headroom_bytes=cap-reserved,
                additional_P32_count_by_allocated_arithmetic=(cap-allocated)//p32,
                additional_P32_count_by_reserved_arithmetic=(cap-reserved)//p32,
                additional_P32_P16_pair_count_by_reserved_arithmetic=(cap-reserved)//(p32+p16)))
        eligible=35 if rank in (0,1,5) else 7
        memory[str(rank)]=dict(cap_bytes=cap,dense_softmax_layers=eligible,local_layers=28,global_layers=7,
            max_baseline_allocated_bytes=max(r['peak_allocated_bytes'] for r in report['rows']),
            max_baseline_reserved_bytes=max(r['peak_reserved_bytes'] for r in report['rows']),by_batch=rows,
            all_dense_layers_P32_bytes=max(r['P32_bytes']*eligible for r in rows),
            conservative_P32_count_all_batches=min(r['additional_P32_count_by_reserved_arithmetic'] for r in rows),
            conservative_pair_count_all_batches=min(r['additional_P32_P16_pair_count_by_reserved_arithmetic'] for r in rows))
        lengths[str(rank)]=[r['tokens'] for r in rows]
    loop=result['measured_loop'];del result
    profile={}
    for rank in (1,4):
        path=HERE/f'e2b-sft-av-cache-profile-readout-resume-20261008-rank{rank}-result-v1.json'
        p=read(path)['profile'];costs=defaultdict(lambda:defaultdict(float))
        for g in p['groups']:
            if g['host_operator'] in ('RecomputeSoftmax','RecomputeSoftmaxBackward'):
                costs[g['module_name']][g['phase']]+=g['CUDA_duration_us']
        candidates=[]
        for name,cost in costs.items():
            candidates.append(dict(module=name,phase_us=dict(cost),
                gross_replay_plus_entire_VJP_us=cost.get('checkpoint_forward_replay',0)+cost.get('autograd_backward',0)))
        profile[str(rank)]=dict(per_layer=candidates,original_coverage=p['coverage'],
            gross_budget_interpretation='Replay+entire backward kernel sum is an intentionally loose diagnostic. VJP remains necessary; original forward still runs and adds FP32 writes. No exposure/whole-step saving bound or cross-rank cause is claimed.')
        refs.append(pin(path));del p
    prior={}
    for name in ('e2b_six_exact_8k_trajectory_deep_v2_r12','e2b_six_exact_8k_trajectory_return_v3_r12',
                 'e2b_six_recompute_8k_trajectory_v1_r12','e2b_six_recompute_8k_trajectory_deep_5090_v2_r12'):
        path=RESULTS/name/'result.json';value=read(path)
        prior[name]=dict(softmax=value['softmax'],checkpoint_cache=value.get('checkpoint_cache'),measured_loop=value['measured_loop'],
            peak_allocated_bytes_per_rank=[max(r['peak_allocated_bytes'] for r in v['rows']) for v in value['per_rank']],
            scope='Older fixed-input no-MLP/AV-cache cohort. Reuses observed saved-probability versus recompute cost only; not a currentAV48 comparison.')
        refs+=[pin(path),pin(RESULTS/name/'receipt.json')]
    failure=RESULTS/'e2b_six_varying_native_8k_cache_control_v1_r12/receipt.json';receipt=read(failure)
    assert receipt['exit_code']==1;refs.append(pin(failure))
    softmax=ROOT/'benchmarks/training_perf/fused_softmax.py';sac=ROOT/'benchmarks/training_perf/selective_checkpointing.py'
    cuda=ROOT/'benchmarks/training_perf/softmax_backward.cu';proxy=HERE/'e2b_softmax_resource_sft_resume_20261008.py'
    checkpoint=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py'
    sources=[softmax,sac,cuda,proxy,checkpoint,HERE/'e2b_sft_critical_path_av_cache_config_resume_20261008.py']
    texts={p.name:p.read_text() for p in sources}
    assert 'ctx.save_for_backward(probability)' in texts[softmax.name]
    assert 'ctx.save_for_backward(scores, mask)' in texts[softmax.name]
    assert 'return holder' in texts[checkpoint.name] and 'out = func(*args, **kwargs)' in texts[checkpoint.name]
    assert 'tree_map(lambda x: _VersionWrapper(_detach_helper(x)), out)' in texts[checkpoint.name]
    assert 'return CheckpointPolicy.PREFER_RECOMPUTE' in texts[sac.name]
    refs += [pin(p) for p in sources]
    operation=read(HERE/'e2b_softmax_resource_readout_result_v3.json')
    retained=RESULTS/'e2b_six_varying_native_update2_capture_v1_r2/worker/rank1-components/attention-cases'
    fixtures={}
    for kind in ('local','global'):
        meta=retained/(kind+'.json');data=retained/(kind+'.safetensors');v=read(meta)
        fixtures[kind]=dict(metadata=pin(meta),existing_tensor_path=str(data),existing_tensor_bytes=data.stat().st_size,
            tensor_SHA256_not_recomputed=True,layer=v['layer'],source_repetition=v['source_repetition'],source_batch_index=v['source_batch_index'],
            source_batch_SHA256=v['source_batch_sha256'],preupdate_adapter_SHA256=v['source_preupdate_adapter_sha256'],
            scale=v['scaling'],mask_window=v['sliding_window'],groups=v['groups'],dtype='CapturedBF16',
            new_fixture_admission_needed='Global payload lacks an earned full-payload pin in this metadata; hash/admit once in a separately allocated preparation before GPU use. Do not claim currentAV48 checkpoint identity from length alone.')
    refs.append(pin(HERE/'e2b_softmax_resource_readout_result_v3.json'))
    out=dict(schema='E2B_selected_AV48_FP32_probability_retention_source_feasibility_v1',status='REJECT_BLANKET_EXACT_SWITCH_PARTIAL_FUNCTIONAL_CACHE_SCREEN_CONDITIONAL',
        references=refs,current_measured_loop=loop,all6_actual_batch_lengths=lengths,actual_memory_budget=memory,
        current_SAC='Only selected frozenMLP mm and representedSM120 AV bmm outputs are MUST_SAVE. There is no FP32 probability output cache; the native softmax C++ APIs are pybind functions and CUDA launches, not a selected functional softmax dispatcher op.',
        checkpoint_semantics='Non-reentrant checkpoint pack hooks retain holders and metadata, not each original saved tensor. ExactSoftmax.save_for_backward(P32) alone therefore does not retain every original-forwardP32 or skip replay; backward obtains replayP32. Merely caching an empty_like allocation would not skip the extension CUDA write and is not a probability operation cache.',
        existing_modes=dict(recompute='Selected interleaved forward_recompute onSM120; native backward_recompute. SaveBF16scores/mask inside the custom function and reconstructP32 insideVJP.',
            saved='Exact native forward returnsP32+P16; backward consumesP32. This is an existing different kernel/reduction route, previously fixed-batch qualified; actual current represented-input check remains required.'),
        prior_saved_vs_recompute=prior,
        adjacent_OOM=dict(receipt=pin(failure),exit_code=1,scope='Older nativeTorch softmax plusMLP capacity cache failed during warmup. This is allocation-pressure evidence, not proof that the proposed functionalP32 cache itself failed.'),
        profile_softmax_cost=profile,
        feasible_new_seams=dict(P32_P16_pair='Wrap the unchanged native.forward as a functional dispatcher op returningboth completed tensors; SAC caches the entire tuple. This skips replayforward and reusesP32 for native backward, but persistently costs6*8*T² bytes/layer. Across all batches the conservative reservation ledger allows zero pairs onr0/r2/r4/r5, one onr1/r3; no useful broad route.',
            P32_only='Functional dispatcher op returns onlyP32 from exactnative.forward; discard itsP16, castP32 toBF16 for AV. SAC saves onlyP32; replay skips native softmax but still casts. Initialforward discards one producedP16 and adds a cast, so extra traffic/kernel cost must be included. Native.backward consumes cachedP32. No new mathematical formula or precision intended.',
            applicability='Prospective single global layer4 onSM120 ranks0/1/5, fixed one retainedP32 per active pass <=2GiB, with original28local/7global layers, MLP selectors and AV cache unchanged. SM89 and all otherlayers remain selectedcurrent route; no unearned dense replacement of packed local path.',
            why_one='Reservation arithmetic permits1/2/0/1/0/1 P32 buffers forr0..5, but two onr1 at7819 tokens leaves only about7MiB before any new allocator/extension overhead. OneSM120 buffer has substantial ledger margin; fit and fragment/working-set cost still require actual observation.',
            lifecycle='Per checkpoint/layer/source pass identity; read-only completedP32; original version checks; exactly one save/replay; no mutation or cross-update reuse; release after backward and restore methods on success/failure. Do not relax checkpoint metadata/count or current source/lease/state/VRAM gates.'),
        cheapest_next_decision=dict(status='No integration or GPU admission performed',
            decision='Does full native.forward+discardP16+cast and cached replaycast+native.backward beat currentinterleaved forward_recompute+backward_recompute on the same represented fixture, after paying extra initial traffic and immutable storage? Reject if slower or negligible before all6 integration.',
            actual_input_route=fixtures,already_earned_local_rows_fixture=operation['selected_proof'],
            numerical='Both routes use exactly the same savedBF16scores and originalBF16mask/addition boundary, and same incomingBF16dP on all8 heads. Check fullforward/dS finite/shape/masked-zero behavior and original-native bits as cheap storage-only diagnostics. Reuse reference only if representedinputs and contract match. Any arithmetic differences need prospectively justified same-inputFP64 forward/VJP distributions and cancellation outliers before advancing; no head0-only, sampled coordinate replacement or changed tolerances.',
            prospective_cost=dict(queued_GPUs=1,physical_GPU6_excluded=True,CPU_threads=1,math_threads=1,RAM_GiB=12,GPU_memory_GiB=12,worker_seconds=130,queue_seconds=150,output_disk_GiB=1,
                optional_CPU_FP64_reference=dict(CPU_threads=1,math_threads=1,AS_RSS_GiB=2,inner_seconds=110,outer_seconds=120)),
            expensive_followup='Only after earned operation and cache lifecycle/memory gain: prepare source-bound selectedAV control/candidate with all6 exclusive original masks/initialstate/Adam limits. No expected whole-update exposure or quality promotion from this audit.'),
        hardware_limit_exposure_or_bandwidth_saturation_claim=False,new_framework_GPU_Docker_network_calls=0,new_tensor_model_or_raw_trace_hashes=0,
        CPU=dict(affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    assert not any(name in sys.modules for name in ('torch','numpy','triton','safetensors'))
    assert out['CPU']['peak_RSS_bytes']<=128*2**20
    with OUT.open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
    signal.alarm(0);print(json.dumps(dict(output=pin(OUT),CPU=out['CPU'])))


if __name__=='__main__':main()
