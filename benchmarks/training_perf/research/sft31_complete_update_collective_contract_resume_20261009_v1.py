"""Actual scalar-only byte/source/cut audit; never rereads traces or tensors."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size<=16*2**20
    return json.loads(Path(path).read_text())


profile_path=HERE/'sft31-complete-update-bottleneck-resume-20261009-result-v1.json'
comm_path=HERE/'sft31-record-param-comms-resume-20261009-result-v1.json'
profile,comm=read(profile_path),read(comm_path)
assert profile['status']=='SIX_SOURCE_BOUND_SCALAR_PROFILES_ASSESSED' and comm['status']=='ONE_SOURCE_BOUND_COMPLETE_UPDATE_COLLECTIVE_SCALARS_EXTRACTED'
assert not profile['all_six_original_strict95_pass'] and not profile['all_six_verified_flow95_pass']
grouped={}
for record in comm['records']:
    args=record['args'];assert args['Rank']==0 and args['Group size']==6 and args['Process Group Ranks']=='[0, 1, 2, 3, 4, 5]'
    assert not record['omitted_non_scalar_arg_keys']
    key=args['Collective name'];row=grouped.setdefault(key,{'count':0,'dtype':args['dtype'],'input_elements':0,'output_elements':0,'input_element_histogram':Counter()})
    assert args['dtype']==row['dtype'];row['count']+=1;row['input_elements']+=args['In msg nelems'];row['output_elements']+=args['Out msg nelems'];row['input_element_histogram'][args['In msg nelems']]+=1
ag,rs=grouped['_allgather_base'],grouped['_reduce_scatter_base']
assert (ag['count'],ag['input_elements'],ag['output_elements'])==(121,9778910856,58673465136)
assert (rs['count'],rs['input_elements'],rs['output_elements'])==(60,46202880,7700480)
assert ag['dtype']==rs['dtype']=='BFloat16' and ag['output_elements']==6*ag['input_elements'] and rs['input_elements']==6*rs['output_elements']
ledger_path=HERE/'sft31-packed-layer-owner-full-v1-plan.json';ledger=read(ledger_path)
grad_true=grad_padded=0;layer_padded=Counter()
for layer in range(60):
    total=0
    for stem,item in ledger['layouts'].items():
        if item['layer']!=layer or not stem.endswith(('self_attn.q_proj','self_attn.v_proj')):continue
        n,k=item['shape'];grad_true+=32*k+n*32
        total+=6*((32+5)//6)*k+6*((n+5)//6)*32
    layer_padded[total]+=1;grad_padded+=total
assert grad_true==43827200 and grad_padded==rs['input_elements'] and dict(layer_padded)=={780480:50,717888:10}
ag_in=ag['input_elements']*2;ag_out=ag['output_elements']*2;ag_rx=5*ag_in
rs_in=rs['input_elements']*2;rs_out=rs['output_elements']*2;rs_ring=5*rs_out
packed=profile['ranks'][0]['logical_packed_H2D_input_bytes'];assert packed==31111299072
assert all(r['logical_packed_H2D_input_bytes']==packed for r in profile['ranks'])
gen4x16=16e9*16*128/130/8;ingress=ag_rx+packed+rs_ring
native=ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py';native_text=native.read_text()
assert 'return _native_forward(inputs, spec)' in native_text and 'return grad_input.reshape(*grad_output.shape[:-1], weight.shape[1]), None, None' in native_text
report={'status':'ACTUAL_COMPLETE_UPDATE_COLLECTIVE_LOGICAL_DOMAINS_ASSESSED','actual_rank0_collectives':grouped,
    'LoRA_RS_source_reconciliation':{'true_elements':grad_true,'padded_elements':grad_padded,'true_BF16_bytes':2*grad_true,'padded_BF16_bytes':rs_in,
        'padded_input_elements_histogram':dict(layer_padded),'source':'q/v rank32 A[row32,K] and B[N,32]; FSDP pads each dim0 shard toceil(N/6).50local layers qN8192/vN4096,10global layers qN16384 and no v projection. Original frozen sentinel and NativeMarlinFixedBase.backward return no frozenW gradient.'},
    'current_AllGather_domain':{'per_rank_local_input_bytes':ag_in,'per_rank_global_output_bytes':ag_out,'per_rank_required_other_rank_BF16_bytes':ag_rx,
        'uniform_ideal_ring_per_rank_send_receive_bytes_each':ag_rx,'all6_ideal_directed_ring_payload_bytes':6*ag_rx,
        'scope':'Current raw BF16 AllGather API,121calls. Uniform6× input/output is earned from actual args. Flat-ring sends/receives are an algorithm model, not measured wire traffic; actual temporal/source attribution remains incomplete.'},
    'current_ReduceScatter_domain':{'per_rank_input_bytes':rs_in,'per_rank_output_bytes':rs_out,'ideal_ring_per_rank_send_receive_bytes_each':rs_ring,'all6_ideal_directed_ring_payload_bytes':6*rs_ring},
    'raw_payload_partition_cut_models':[{'ranks_A':k,'ranks_B':6-k,'AG_A_to_B_bytes_min_without_compression':k*ag_in,'AG_B_to_A_bytes_min_without_compression':(6-k)*ag_in,
        'RS_partial_reduction_A_to_B_bytes':(6-k)*rs_out,'RS_partial_reduction_B_to_A_bytes':k*rs_out} for k in range(1,6)],
    'partition_cut_limits':'API raw payload lower-bound model with arbitrary operand values and no compression/multicast or preexisting remote values. Repeated ring crossings, LL flags/headers/retries, host staging and actual PCIe tree/switch/NUMA cuts can add traffic. These are not physical topology capacities or a lower bound on the training objective: immutable frozen weights can avoid communication by changing ownership.',
    'same_update_packed_H2D_domain':{'per_rank_bytes':packed,'all6_logical_bytes':6*packed,
        'source_window':'Counter delta from warmuprow0 readout to measuredupdate1 readout. Actual no-quality profile has no native inference between them. hot_layer_retention counts only actual preparation misses n*k*9/16, underlying q_layout.to(device)+s_layout.to(device); complete-update profiler encloses the forward/backward calls and synchronizes each phase. Counter fields are cumulative; row difference excludeswarmup. Export/state-save does not call native preparation.',
        'limits':'Logical input uploads, not PM hardware bytes. Copied/pageable/staged buffers and repeated native allocation/repack overhead remain distinct.'},
    'conditional_one_endpoint_model':{'assumptions':'Only if the same update AG other-rank payload, hostpacked inputs and ideal RS payload all cross the same one-direction Gen4x16 endpoint ingress, no alternative link and no compression. PCIe generation/width/path/source overhead require root live topology admission.',
        'AG_plus_packed_bytes':ag_rx+packed,'AG_plus_packed_plus_RS_bytes':ingress,'optimistic_Gen4x16_encoding_B_per_s':gen4x16,
        'optimistic_seconds_min_AG_packed':(ag_rx+packed)/gen4x16,'optimistic_seconds_min_AG_packed_RS':ingress/gen4x16,
        'scope':'Conditional raw ingress floor only; no measured bandwidth/utilization/physics-limit claim.'},
    'current_timing_scope':{'local_windows_seconds':[r['timeline']['complete_update_trace_us']/1e6 for r in profile['ranks']],
        'local_compute_unions_seconds':[r['timeline']['GPU_compute_union_us']/1e6 for r in profile['ranks']],
        'local_NCCL_unions_seconds':[r['timeline']['GPU_NCCL_union_us']/1e6 for r in profile['ranks']],
        'local_idle_unions_seconds':[r['timeline']['GPU_idle_union_us']/1e6 for r in profile['ranks']],
        'coverage':'All six .95 strict and verified-flow gates fail. GPUbusy includes NCCL polling; kernel/CPU phases overlap. Small LoRA RS payload with long executed RS durations supports a readiness/synchronization investigation, not an identified straggler or wire saturation.'},
    'next_hotpath_decision':{'route':'Keep original frozen dense BF16 local DTensor shards, ignore410 projections in FSDP. Unchanged native packed forward/replay needs no fullW. At exact backward layer-entry, gather dense BF16 original shards once and use unchanged BF16 dense input VJP. LoRA/norm/root FSDP and all optimizer/state/seed/head controls stayoriginal.',
        'expected_logical_effect':'Remove unused frozen forward allgathers; backward dense weight still necessary for current VJP. No extra all60 compressedGPUcache, fullweight GPU replica or compressed dequant arithmetic. Actual speed/memory tradeoff remains unmeasured.',
        'reuse':'Actual two-layer uncompressed BF16 owner checkpoint C0 plus backward/FP64 operation evidence; current source bridge and hostpacked hot7/mapped lifetime requireprospectivequalification. LaterFULL60 compressed-owner2.45% slowdown remains separate.',
        'risk':'Saved DTensor checkpoint metadata, hook ordering60..0, perchunk collective prohibition, strides, one-layer transient/gather/contiguous copies and exact represented weights. Emptyignored_params without managed backward owner would leave wrong localW VJP or implicit redistribution.',
        'gate':'Before fullmodel: source-inverse bridge to current pinnednative, two actual layers4/5 with unequalchunks, coldreset/common qvstate, all6 same-gather-order/lifetime/memory/finite/numerical/distributed guards. Reuse retained references only for exactlysame operands/math; no new12arrayFP64 merely for hashing. Original bounded120/150 diagnosticcost requires separate root allocation.'},
    'hardware_limit_proven':False,'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started,'trace_reads':0,'tensor_reads':0,'framework_imports':0,'GPU_calls':0}}
venv=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
paths=[Path(__file__).resolve(),profile_path,comm_path,ledger_path,native,
    ROOT/'grpo_workstation_lab/adapters/qat_full_update.py',venv/'torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py',
    venv/'torch/distributed/fsdp/_fully_shard/_fsdp_param.py',venv/'torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py',
    venv/'torch/include/torch/csrc/distributed/c10d/ParamCommsUtils.hpp',
    HERE/'sft31-native-packed-backward-resume-20261008-cache-v1.py',HERE/'sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py',
    HERE/'sft31_host_layout_critical_profile_resume_20261008_worker_v3.py',HERE/'sft31-packed-layer-owner-full-v1-actual-readout.json',
    HERE/'sft31-layer-owner-checkpoint-readout-v1.json',HERE/'sft31-layer-owner-lora-fp64-readout-v2.json',
    HERE/'sft31_layer_backward_owner_v1.draft.py',HERE/'sft31-packed-owner-full-loader-v1.py']
report['source_sha256']={str(p):sha(p) for p in paths}
output=HERE/'sft31-complete-update-collective-contract-resume-20261009-result-v1.json'
with output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'path':str(output),'SHA':sha(output),'AG_receive_bytes':ag_rx,'RS_ring_bytes':rs_ring,'conditional_Gen4_ingress_min_seconds':ingress/gen4x16,'CPU':report['CPU']}))
