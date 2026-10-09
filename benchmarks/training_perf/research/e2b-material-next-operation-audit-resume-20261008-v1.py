"""Tiny retained-metadata/source decision; no arrays, model, trace or GPU reads."""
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
OUT=HERE/'e2b-material-next-operation-decision-resume-20261008-v1.json'
began=time.monotonic();signal.alarm(110)
assert sorted(os.sched_getaffinity(0))==[46] and not os.environ.get('CUDA_VISIBLE_DEVICES')
assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
refs=[]
def load(path):
    path=Path(path);assert path.stat().st_size<8*2**20
    b=path.read_bytes();refs.append(dict(path=str(path),sha256=hashlib.sha256(b).hexdigest()))
    return json.loads(b)

soft=load(HERE/'e2b-softmax-probability-retention-resume-20261008-feasibility-v2.json')
step=soft['current_measured_loop']['seconds']/48
costs={};single=None
for rank in (1,4):
    v=load(HERE/f'e2b-sft-av-cache-profile-readout-resume-20261008-rank{rank}-result-v1.json')['profile']
    grouped=defaultdict(lambda:dict(count=0,CUDA_duration_us=0.))
    for g in v['groups']:
        if (g['module_name'] in [f'module.text_model.layers.{i}.self_attn' for i in (4,9,14,19,24,29,34)]
            and g['host_operator']=='aten::bmm' and g['phase'] in ('forward','checkpoint_forward_replay')
            and '64x64_tn_align1' in g['kernel_name']):
            row=grouped[g['phase']];row['count']+=g['count'];row['CUDA_duration_us']+=g['CUDA_duration_us']
    assert set(grouped)=={'forward','checkpoint_forward_replay'} and all(x['count']==7 for x in grouped.values())
    costs[str(rank)]=dict(global_QK_by_phase=dict(grouped),global_QK_sum_us=sum(x['CUDA_duration_us'] for x in grouped.values()),
        coverage=v['coverage'],classification='Forward/replay aten.bmm TN global7 join plus original source/captured QK operation. Original strict association failures remain; no whole-step exposure or backward-name attribution.')
    if rank==1:
        single=next(x['gross_replay_plus_entire_VJP_us'] for x in soft['profile_softmax_cost']['1']['per_layer'] if x['module']=='module.text_model.layers.4.self_attn')
    del v
rows=[]
for rank,Ts in soft['all6_actual_batch_lengths'].items():
    for batch,T in enumerate(Ts):
        sizes=[min(64,T-i) for i in range(0,T,64)];blocks=len(sizes)
        skipped=(T*T-sum(x*x for x in sizes))//2
        assert all((i+1)*64<=j*64 for i,j in [(0,1),(blocks-2,blocks-1)])
        rows.append(dict(rank=int(rank),batch=batch,tokens=T,tile64_blocks=blocks,
            total_dense_cells=T*T,fully_future_tile_cells=skipped,future_tile_cell_fraction=skipped/(T*T),
            one_QK_dense_logical_FLOPs=2*8*512*T*T,one_QK_skippable_logical_FLOPs=2*8*512*skipped,
            measured_FW_plus_replay_calls_global7=8*7*2))
old=load(HERE/'e2b-attention-bmm-alignment-resume-20261008-operation-readout-result-v1.json')
allheads=load(HERE/'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-readout-result-v3.json')
global_path=ROOT/'benchmarks/results/training_perf/e2b_six_varying_native_update2_capture_v1_r2/worker/rank1-components/attention-cases/global.json'
global_meta=load(global_path);assert global_meta['head_dim']==512 and global_meta['groups']==8 and global_meta['scaling']==1 and global_meta['sliding_window'] is None
prior={}
for name in ('e2b-query-tiled-attention-readout-resume-20261008-result-v1.json','e2b-query-tiled-attention-fp64-readout-resume-20261008-result-v1.json','e2b-query-tiled-attention-windowed-fp64-readout-resume-20261008-result-v1.json','e2b-attention-bmm-alignment-resume-20261008-fp32-readout-result-v1.json'):
    v=load(HERE/name);prior[name]=v['status'];del v
for rel in ('fused_softmax.py','window_attention.py','attention_capture.py','sft.py','softmax_backward.cu','research/e2b_softmax_resource_sft_resume_20261008.py','research/e2b_sft_av_cache48_v2_resume_20261008.py','research/e2b_query_tiled_attention_windowed_fp64_resume_20261008.py','research/e2b_compact_attention_cuda_resume_20261008.cu'):
    p=HERE.parent/rel;b=p.read_bytes();assert len(b)<2**20
    refs.append(dict(path=str(p),sha256=hashlib.sha256(b).hexdigest()))
    if rel=='window_attention.py':assert 'Packed QK changed arithmetic on SM120' in b.decode()
    if rel=='sft.py':assert 'self.text_model(input_ids=ids, use_cache=False)' in b.decode()
budget=dict(coordinate_BF16_ULP=1.5,full_case_reference_RMS_allowance=1e-6,each_row_RMSE_over_reference_row_RMS=.0045,
    nonzero_error_on_exact_zero_reference_rows=0,all8_heads_required=True,finite=True,
    distributions='Coordinate budget-ratio histogram, row relative RMSE p50/p95/p99/max, full-case relative L2 and significant coordinate/outlier inspection; native controls assessed under identical unrelaxed gates.')
out=dict(schema='e2b_material_next_operation_source_decision_v1',status='HOLD_P32_TRAINING_INTEGRATION_PREPARE_ISOLATED_GLOBAL_TRIANGULAR_QK_ONLY',references=refs,
    P32_decision=dict(selected48_source_eligibility=dict(SM120_ranks=[0,1,5],single_global_layer=4,measured_saves_per_rank=48,measured_replays_per_rank=48,total_measured_saves=144,total_measured_replays=144,warmup_not_measured=True),
        measured48_loop_seconds=step*48,measured48_mean_update_seconds=step,observed_rank1_layer4_replay_plus_ENTIRE_VJP_us=single,
        diagnostic_fraction_of_mean_step=single/1e6/step,assumption_only_48_loop_upper_seconds=48*single/1e6,
        hard_selected48_time_upper_established=False,
        scope='The 6.275ms sum is a loose observed one-batch replay+entireVJP budget; VJP still executes, FP32 writes/casts add cost, other ranks/lengths have no per-op timing. Multiplying by48 assumes unchanged representative cost and is not an exact48 bound. Source eligibility/counts are exact; no exposed or measured savings.',
        decision='Hold full training integration: observed single-layer scope is only0.4204% of meanstep even under implausible wholeVJP elimination; prefer material operation before paying lifecycle/numerical/quality integration cost.'),
    measured_affected_global_QK=costs,exact_selected48_global_QK_source_calls=dict(original_forward=2016,checkpoint_forward_replay=2016,total=4032,heads_per_call=8,feature_reduction=512),
    all6_geometry_work_ledger=rows,logical_QK_FLOPs_skippable_selected48=sum(x['one_QK_skippable_logical_FLOPs']*x['measured_FW_plus_replay_calls_global7'] for x in rows),
    candidate=dict(scope='Global7/D512 triangular QK forward only; other attention and full dense backward unchanged. No executable component or integration qualified by this audit.',
        algorithm='Skip only whole future64x64 output tiles, compute the full512 feature reduction on each included tile; return original denseBF16 score layout and write finite+0 to future entries including within diagonal tiles. Pay all allocation/zero-fill/tail costs. Original scale1, full-index BF16 mask-add/FP32 softmax/recomputeVJP, BF16 probability, AV, MLP/AV cache selectors and backward remain.',
        numerical_contract='Same represented BF16Q,K and fullD512 contraction/FP32 accumulator/BF16score store. New reduction/launch ordering is not assumed bitexact or accuracy-qualified. Raw future scores deliberately differ but their original masked values must remain equal; judge allowed score/VJP errors numerically, raw exact hashes diagnostic.',
        omission_guard='Require entire original mask zeros on j<=i and BF16min(0xff7f) on j>i, constant/non-grad, unmasked diagonal, finite BF16Q/K/V/gO and Q/K abs<=65536. Full native score domain must be finite and masked-add rounding unaffected; never silently remove upperNaN/Inf or overflow, arbitrary/bidirectional/padding masks. Initial fixture qualification observes this; later live integration requires bounded validation/lifetime/version gates.',
        work_claim='About49.6% of dense output-product work is in fully future64x64 tiles; dense score writes/softmax/AV/densebackward remain. This is logical FLOP count, not physical instructions, predicted speedup or hardware ceiling.',
        performance_decision='Complete native versus triangle operation ABBA, with allocation/upperzero writes, original strides and all8 trueheads. Stop if complete median exceeds native by1.10. Advance only with material complete-cost benefit and source/numerical gates; no all6 trial before component evidence.',
        prospective_forward_and_gradient_tolerances=budget,
        reference='Full QK perhead F64 from identical representedQ/K. Use identical represented incomingdScore for both dense backward controls. Preserve exact/native bytes regression for unchanged densebackward; if backward/representedincoming changes, compare dQ/dK perhead and finalsharedGQA against same-inputF64 with declared budgets. QK pass alone never qualifies completeattentionVJP; changed allowedBF16scores invalidate softmax reference reuse and require affected pipeline checks before integration.'),
    fixture=dict(old_full8_global_metadata=global_meta,tensor_path=str(global_path.with_suffix('.safetensors')),tensor_bytes=global_path.with_suffix('.safetensors').stat().st_size,
        availability='Actual all8Q,K,V,mask,output,upstreamgO continuousupdate2/batch1/T7436 fixture exists. Component agent owns cheap header/geometry review and future earned full-payload pin after pair. Derive dScore once via original nativeQK/current FP32softmaxVJP/nativeAV on originalgO,V; freeze that exact represented incoming forboth arms.',
        source_scope='Existing old owner/helper/source gap remains explicit. Newly admitted exact input fixture is operation-only; no retroactive old/currentAV48 fullrecipe gradient/source qualification. No new fullmodel capture unless fixture header/math validation fails.',
        head0_QK_available=next(x for x in old['cases'] if x['name']=='forward-QK')['name'],
        current_source_closed_capture_scope=allheads['status'],current_source_closed_all8_Q_available=False,
        incoming_all8_available_from_dQ_operation=next(x['proof'] for x in allheads['operations'] if x['name']=='backward-QK-1')),
    prior_attempts=dict(statuses=prior,compact='Existing compactCUDA is explicitlySM89 finite-localD256; global remains native. ExistingSM120 localpackedQK changed arithmetic and fallback retained; no unearnedSM120 local promotion.',
        flash='Existing Flash/SDPA and FP32/F64 query tiling change score/probability/cast/reduction boundaries and do not qualify selected BF16 score math. No duplicate fullmodel query-tiling or precision retry.',
        padding='Existing odd-length8/16 pad head0 screen already tested7437 and retained strict AV/backward failures/source gaps; compensated grouped AV fixedgeometry gain rejected0.0371%. Current SFT feeds each unpadded whole example; loss-mask prefix tokens remain causalKV support and cannot be dropped as padding.',
        ready_global_triangle=False,untested_scope='No selected globalBF16 full-index-softmax triangularQK component identified; component agent prepares only this limited seam.'),
    prospective_resource_cost=dict(status='HELD_NO_DISPATCH',fixture_pin_after_pair=dict(CPU=1,math=1,AS_MiB=256,RSS_MiB=256,inner_seconds=110,outer_seconds=120,reads_only_one_existing_308MB_payload=True),
        component=dict(GPUs=1,physical_GPU6_excluded=True,CPU=1,math=1,RAM_GiB=16,VRAM_GiB=12,worker_seconds=150,queue_seconds=180,disk_GiB=6,model_loads=0,optimizer_steps=0),
        decision='Can triangle QK preserve declared represented-input accuracy and produce material complete-cost savings before any full6 integration? Cost includes native-derived fixedincoming and at most one shared fullF64QK reference; reference reuse only with exact represented input/contract identity. Root finalizes actual packet/caps.'),
    hardware_limit_or_gain_proven=False,new_GPU_framework_Docker_network_calls=0,new_tensor_model_or_rawtrace_payload_reads_or_hashes=0,
    CPU=dict(affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
assert not any(x in sys.modules for x in ('torch','numpy','triton','safetensors')) and out['CPU']['peak_RSS_bytes']<=128*2**20
with OUT.open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
signal.alarm(0);print(json.dumps(dict(output=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),CPU=out['CPU'])))
