"""Compact source-supported timing table from retained v1 analysis; no trace reread."""
import ast
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import urllib.request

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STEM='e2b_sft_current_avcache_causal_profile_resume_20261009'
INPUT=HERE/(STEM+'_readout_result_v1.json')
INPUT_SHA='5b903eff999967722e41ac13b25697b210a3724996fbc426163d8b45f2c304f7'
FIELD_PROOF=HERE/(STEM+'_readout_native_profiler_field_source_v1.json')
OUTPUT=HERE/(STEM+'_readout_followthrough_result_v1.json')
NOTE=HERE/(STEM+'_readout_next_decision_v1.md')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def require(value,message):
    if not value:raise ValueError(message)
def union(intervals):
    total=0.;end=None
    for a,b in sorted(intervals):
        if end is None or a>end:total+=b-a
        else:total+=max(0,b-end)
        end=b if end is None else max(end,b)
    return total


def source_proof():
    native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    version=native/'version.py';header=native/'include/torch/csrc/profiler/util.h'
    declarations={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(version.read_text()).body
                  if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant)}
    commit=declarations['git_version'];require(commit=='cf30153c4c131c8164ee7798e5022d810682e2cb','Installed declared profiler commit')
    source=header.read_text()
    for text in ('kSeqNum = "Seq"','kCommsName = "Collective name"','kDtype = "dtype"',
                 'kInMsgNelems = "In msg nelems"','kGroupRanks = "Process Group Ranks"'):
        require(text in source,'Installed native profiler field definition missing')
    url=f'https://raw.githubusercontent.com/pytorch/pytorch/{commit}/torch/csrc/profiler/util.cpp'
    with urllib.request.urlopen(url,timeout=15) as response:payload=response.read(128*1024+1)
    require(len(payload)<=128*1024,'Bounded primary-source receipt')
    code=payload.decode()
    require('auto seqNum = debugInfo->getSequenceNumber();' in code and
            'map.emplace(kSeqNum, std::to_string(seqNum));' in code,'Exact declared commit sequence serialization')
    value=dict(schema='e2b_current_native_profiler_Seq_field_source_v1',status='SUPPORTED_BY_INSTALLED_HEADER_AND_DECLARED_COMMIT_SOURCE',
        installed_version_file=dict(path=str(version),sha256=sha(version)),installed_util_header=dict(path=str(header),sha256=sha(header)),
        declared_version=declarations['__version__'],declared_git_commit=commit,
        primary_util_cpp_url=url,primary_util_cpp_sha256=hashlib.sha256(payload).hexdigest(),
        native_field='Seq',meaning='ParamCommsDebugInfo sequence number serialized through native kSeqNum; distinct from autograd Sequence number.',
        native_build_reproducibility_or_binary_hash_verified=False,framework_imports=0,GPU_calls=0,raw_trace_reads=0)
    write(FIELD_PROOF,value);return value


def main():
    require(sorted(os.sched_getaffinity(0))==[45] and not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU45/noGPU')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));began=time.monotonic()
    require(sha(INPUT)==INPUT_SHA,'Retained v1 analysis changed')
    value=json.loads(INPUT.read_text());source=source_proof();rows=[];native_matches=[]
    origin=min(r['full_update_phase_scopes'][0]['trace_begin_us']+(r['clock']['offset_lower_us']+r['clock']['offset_upper_us'])/2 for r in value['ranks'])
    ready_max=max(r['last_observed_local_producer']['GPU_ready_upper_host_us'] for r in value['ranks'])
    for rank in value['ranks']:
        offset=(rank['clock']['offset_lower_us']+rank['clock']['offset_upper_us'])/2
        uncertainty=rank['clock']['offset_uncertainty_us']/2
        phase=rank['full_update_phase_scopes'][0];cpu=[];kernels=[]
        for event in rank['native_collectives']:
            if event['collective_name']!='allreduce':continue
            a=event['native_args'];seq=a.get('Seq')
            require(type(seq) is int and seq>=0 and a['dtype']=='BFloat16'
                and json.loads(a['Process Group Ranks'])==list(range(6)),'Actual native collective sequence/dtype/ranks')
            row=dict(rank=rank['rank'],native_sequence=seq,kind=a['Collective name'],dtype=a['dtype'],
                nelems=a['In msg nelems'],logical_payload_bytes=event['logical_input_payload_bytes'],
                external_id=event['external_id'],comms_id=a.get('Comms Id'),
                start_ms=(event['trace_start_us']+offset-origin)/1000,
                end_ms=(event['trace_start_us']+event['trace_duration_us']+offset-origin)/1000,
                duration_ms=event['trace_duration_us']/1000,clock_half_uncertainty_ms=uncertainty/1000,
                native_cuda_correlation=a.get('correlation'))
            (cpu if event['name']=='record_param_comms' else kernels).append(row)
        logical=sum(e['logical_payload_bytes'] for e in cpu)
        total=rank['DDP_logging_after']['total_parameter_size_bytes']
        require(logical==total==sum(p['numel']*p['element_size'] for p in rank['local_producers']),
                'Actual native allreduce payload sum matches full100 adapter byte inventory')
        for c in cpu:
            matches=[k for k in kernels if all(k[field]==c[field] for field in
                ('native_sequence','kind','dtype','nelems','logical_payload_bytes','external_id','comms_id'))]
            require(len(matches)==1,'Unique CPU/kernel native collective metadata join')
            k=matches[0]
            native_matches.append(dict(CPU=c,GPU=k,external_and_native_collective_metadata_join=True,
                native_runtime_launch_correlation_reverified=False,DDP_parameter_byte_aggregate_join=True,
                exact_DDP_bucket_membership_join=False,PCIe_wire_time=None,exposed_wire_wait=None))
        comm_interval=union([(k['start_ms'],k['end_ms']) for k in kernels])*1000
        noncomm_sum=rank['profile']['GPU']['kernel_duration_sum_us']-rank['profile']['GPU']['NCCL_name_diagnostic_duration_us']
        lower=max(0,phase['kernel_union_us']-comm_interval)
        upper=min(phase['kernel_union_us'],noncomm_sum)
        # Broadcast NCCL activity is outside these allreduce intervals: retain
        # conservative uncertainty rather than asserting exact local union.
        lower=max(0,lower-rank['profile']['GPU']['NCCL_name_diagnostic_duration_us']+comm_interval)
        final=rank['last_observed_local_producer'];groups=defaultdict(float)
        for g in rank['profile']['groups']:groups[g['module_class']+'/'+g['phase']]+=g['CUDA_duration_us']/1000
        last_end=max(k['end_ms'] for k in kernels)
        last_ready=[(final['GPU_ready_lower_host_us']-origin)/1000,(final['GPU_ready_upper_host_us']-origin)/1000]
        rows.append(dict(rank=rank['rank'],architecture='SM120' if rank['rank'] in (0,1,5) else 'SM89',
            original95_coverage=rank['profile']['coverage']['verified_direct_or_autograd_flow_fraction'],
            original95_pass=rank['profile']['coverage']['verified_alternative_gate_pass'],
            forward_backward_wall_ms=phase['interval_us']/1000,kernel_union_ms=phase['kernel_union_us']/1000,
            no_kernel_ms=phase['no_kernel_interval_us']/1000,no_kernel_is_proven_removable=False,
            local_nonNCCL_kernel_union_bounds_ms=[lower/1000,upper/1000],exact_local_union_unknown=True,
            local_final_gradient_host_ms_bounds=last_ready,
            readiness_lag_to_latest_local_gradient_ms_bounds=[(ready_max-final['GPU_ready_upper_host_us'])/1000,
                (ready_max-final['GPU_ready_lower_host_us'])/1000],
            first_allreduce_enqueue_ms=min(c['start_ms'] for c in cpu),last_allreduce_enqueue_ms=max(c['start_ms'] for c in cpu),
            final_allreduce_kernel_end_ms=last_end,
            after_local_final_gradient_to_final_collective_end_ms_bounds=[last_end-last_ready[1],last_end-last_ready[0]],
            after_latest_local_gradient_to_final_collective_end_ms=last_end-(ready_max-origin)/1000,
            tail_is_not_proven_wire_or_exposed_wait=True,logical_allreduce_bytes=logical,
            DDP_logging_bucket_sizes_stale_or_membership_unverified=rank['DDP_logging_after']['bucket_sizes'],
            source_group_diagnostic_ms=dict(sorted(groups.items(),key=lambda x:-x[1]))))
    late=sorted(rows,key=lambda r:r['local_final_gradient_host_ms_bounds'][0])
    first=late[-1];second=late[-2]
    gap=[first['local_final_gradient_host_ms_bounds'][0]-second['local_final_gradient_host_ms_bounds'][1],
         first['local_final_gradient_host_ms_bounds'][1]-second['local_final_gradient_host_ms_bounds'][0]]
    result=dict(schema='e2b_current_avcache_causal_compact_followthrough_v1',status='RETAINED_SOURCE_SUPPORTED_TIMING_TABLE_WITH_GAPS',
        input=dict(path=str(INPUT),sha256=INPUT_SHA),source_field_proof=dict(path=str(FIELD_PROOF),sha256=sha(FIELD_PROOF)),
        reader_sha256=sha(__file__),all12_selected_loss_preclip_gradient_rows_exact=True,all6_cache_source_lease_UUID_guards_pass=True,
        original95_gate_preserved=True,original95_all6_pass=False,new95_pass_claim=False,
        wall_domain='Milliseconds from earliest current forward marker converted into this boot shared perf-counter domain; each trace clock bracket and CUDA-origin bracket is retained.',
        crossrank_clock_brackets_verified=True,rows=rows,native_collective_pairs=native_matches,
        unique_last_observed_local_gradient_rank=first['rank'],exact_complete_update_critical_rank=None,
        last_vs_second_local_gradient_ms_bounds=gap,
        rank1_only_acceleration_scope='If every other rank arrival remains fixed, eliminating rank1 local work can move the last-local-gradient milestone by at most the reported upper gap before rank4 takes over; not a measured whole-update speed bound.',
        rank1_reliable_hot_path='Attention: autograd backward527.253ms, forward306.401ms, checkpoint replay217.379ms diagnostic sums, under rank1 original97.639% gate.',
        next_prepared_decision='Current source/retained-input census for architecture-specific attention layout/replay changes on SM120 and SM89 together. Prepare a bounded component screen only when the exact current primitive and represented inputs/incoming gradient are source-bound; no new profile solely for coverage.',
        predicted_1_5_or_2_gain=None,removable_critical_path_fraction=None,controlled_performance=False,quality_claim=False,hardware_limit=False,
        CPU_resources=dict(seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        raw_trace_reads=0,framework_imports=0,GPU_calls=0)
    write(OUTPUT,result)
    text=['# Current small-SFT diagnostic decision','',
        'All12 selected loss/preclip-gradient rows and all6 cache/source/lease/UUID gates pass. '
        'This is one profiled update, with unchanged native math and DDP; it establishes no speed or quality best.','',
        '| GPU | Family | Fwd/back ms | Kernel union ms | No-kernel ms | Original coverage | Last local gradient ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        bounds=r['local_final_gradient_host_ms_bounds']
        text.append(f'| {r["rank"]} | {r["architecture"]} | {r["forward_backward_wall_ms"]:.2f} | {r["kernel_union_ms"]:.2f} | {r["no_kernel_ms"]:.2f} | {100*r["original95_coverage"]:.2f}% | {bounds[0]:.2f}–{bounds[1]:.2f} |')
    text+=['',f'GPU1 is the unique last observed local-gradient producer. Its gap over GPU4 is {gap[0]:.2f}–{gap[1]:.2f}ms. '
        'Optimizing only GPU1 reaches another rank quickly if other arrivals remain fixed; this does not prove the complete-update critical rank.','',
        'GPU1 passes the original95% source gate at97.639%. Its attention backward/forward/replay diagnostic sums are '
        '527.253/306.401/217.379ms. Prioritize current attention algorithms/layouts across both GPU families. '
        'Bind the actual primitive, represented inputs and incoming gradient before a component screen; reuse retained numerical references when their contract matches.','',
        'The two actual BF16 allreduces carry1,048,576 and9,666,560 logical bytes per rank. '
        'Native Seq25/26, type/dtype/nelems/ranks/external IDs and Comms IDs join CPU and kernel metadata. '
        'The installed native header defines Seq; the exact declared PyTorch commit serializes the native sequence number to that key. '
        'Runtime launch correlation and exact DDP bucket membership remain unverified in retained v1. '
        'The original all6 95% gate remains failed; no kernel was excluded to change that verdict.','',
        'NCCL durations include overlap and peer arrival. Logical bytes are not PCIe wire bytes; post-producer tails are not proved wire waits. '
        'No-kernel intervals are not proved removable launch overhead. The current1.5×/2× opportunity and time to equivalent quality remain unknown.','',
        f'Primary native field semantics: [{source["declared_git_commit"][:12]} util.cpp]({source["primary_util_cpp_url"]}).',
        f'Machine-readable evidence: `{OUTPUT.name}`; retained original: `{INPUT.name}`.']
    with NOTE.open('x') as stream:stream.write('\n'.join(text)+'\n')
    print(json.dumps(dict(status=result['status'],output=dict(path=str(OUTPUT),sha256=sha(OUTPUT)),
        note=dict(path=str(NOTE),sha256=sha(NOTE)),last_local_gradient_rank=first['rank'],last_vs_second_gap_ms=gap,CPU=result['CPU_resources'])))


if __name__=='__main__':main()
