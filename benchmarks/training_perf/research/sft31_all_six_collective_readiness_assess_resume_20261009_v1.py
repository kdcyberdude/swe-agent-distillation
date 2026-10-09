"""Earned all-six scalar contracts/host entries; no new trace or GPU reads."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
Q=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs';START=time.monotonic()


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size<=16*2**20
    return json.loads(Path(path).read_text())


def actual_cpu(label,result):
    folder=Q/label;job,launch,receipt=[read(folder/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
    assert job['gpus']==[] and job['kind']=='cpu' and receipt['command']==job['command'] and sha(folder/'job.json')==launch['job_sha256']
    assert job['command'][job['command'].index('--output')+1]==str(result)
    ap=Path(job['command'][job['command'].index('--plan')+1]);plan=read(ap)
    assert launch['source_sha256']==job['source_sha256']=={**plan['source_sha256'],str(ap):sha(ap)}
    for digest in set(job['source_sha256'].values()):assert sha(folder/'sources'/digest)==digest
    return [folder/'job.json',folder/'launch.json',folder/'receipt.json',ap]


def key(row):
    a=row['args'];return (a['Process Group Name'],a['Seq'],a['Comms Id'])


def main():
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert resource.getrlimit(resource.RLIMIT_AS)[0]<=256*2**20
    sources=[Path(__file__).resolve()];ranks=[];profiles=[];maps=[];contracts=[]
    for rank in range(6):
        path=HERE/('sft31-record-param-comms-resume-20261009-result-v1.json' if rank==0 else
            f'sft31-remaining-comm-args-resume-20261009-rank{rank}-result-v1.json')
        label='sft31_record_param_comms_resume_20261009_v1' if rank==0 else f'sft31_remaining_comm_args_rank{rank}_resume_20261009_v1'
        sources.extend(actual_cpu(label,path));sources.append(path);d=read(path)
        assert d['status']=='ONE_SOURCE_BOUND_COMPLETE_UPDATE_COLLECTIVE_SCALARS_EXTRACTED' and d['rank']==rank and d['record_count']==183
        assert not d['strict95_original_gate_pass'] and not d['verified_flow95_original_gate_pass']
        rows=d['records'];assert all(not row['omitted_non_scalar_arg_keys'] for row in rows)
        by_key={key(row):row for row in rows};assert len(by_key)==183
        histogram=Counter()
        for row in rows:
            a=row['args'];assert a['Rank']==rank and a['Group size']==6 and a['Process Group Ranks']=='[0, 1, 2, 3, 4, 5]'
            histogram[(a['Collective name'],a['dtype'],a['In msg nelems'],a['Out msg nelems'])]+=1
        contracts.append(histogram);maps.append(by_key);ranks.append(d)
        version=5 if rank in (2,4) else 4
        p=HERE/f'sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-rank{rank}-result-v{version}.json'
        sources.append(p);profiles.append(read(p));assert profiles[-1]['trace_SHA']==d['trace_SHA']
    assert all(c==contracts[0] for c in contracts) and all(set(m)==set(maps[0]) for m in maps)
    comparable_args=('Collective name','dtype','In msg nelems','Out msg nelems','Process Group Description',
        'Global rank start','Global rank stride','Group size','Process Group Ranks','Is asynchronized op')
    joined=[]
    clock_bases=[r['trace_clock_metadata']['actual_top_level_scalar_fields']['baseTimeNanoseconds'] for r in ranks[1:]]
    assert len(set(clock_bases))==1
    for identity,first in maps[0].items():
        rows=[m[identity] for m in maps];a=first['args']
        assert all(all(row['args'][k]==a[k] for k in comparable_args) for row in rows)
        timestamps=[r['ts'] for r in rows];ends=[r['ts']+r['dur'] for r in rows]
        latest=max(range(1,6),key=lambda rank:timestamps[rank])
        joined.append({'PG':identity[0],'Seq':identity[1],'Comms_Id':identity[2],
            'operation':a['Collective name'],'dtype':a['dtype'],'input_elements':a['In msg nelems'],'output_elements':a['Out msg nelems'],
            'exact_event_external_ids':[r['args']['External id'] for r in rows],
            'raw_host_entry_ts_us':timestamps,'raw_host_exit_ts_us':ends,
            'five_known_origin_host_entry_spread_us':max(timestamps[1:])-min(timestamps[1:]),
            'latest_CPU_entry_rank_among1_to5':latest,
            'all_six_raw_host_entry_spread_us_unqualified_clock0':max(timestamps)-min(timestamps)})
    entry_groups={}
    for op in sorted({r['operation'] for r in joined}):
        rows=[r for r in joined if r['operation']==op];spreads=[r['five_known_origin_host_entry_spread_us'] for r in rows]
        entry_groups[op]={'count':len(rows),'five_known_origin_CPU_entry_spread_us':{
            'median':statistics.median(spreads),'max':max(spreads),'p90_observed_order_statistic':sorted(spreads)[int(.9*(len(spreads)-1))]},
            'latest_CPU_entry_rank_counts_among1_to5':dict(Counter(r['latest_CPU_entry_rank_among1_to5'] for r in rows)),
            'not_GPU_readiness':True,'not_additive_or_exposed_wait':True}
    audit=HERE/'sft31-complete-update-collective-contract-resume-20261009-result-v1.json';old=read(audit);sources.append(audit)
    ag_input=sum(2*r['input_elements'] for r in joined if r['operation']=='_allgather_base')
    ag_output=sum(2*r['output_elements'] for r in joined if r['operation']=='_allgather_base')
    rs_input=sum(2*r['input_elements'] for r in joined if r['operation']=='_reduce_scatter_base')
    rs_output=sum(2*r['output_elements'] for r in joined if r['operation']=='_reduce_scatter_base')
    assert (ag_input,ag_output,rs_input,rs_output)==(19557821712,117346930272,92405760,15400960)
    assert ag_output==6*ag_input and rs_input==6*rs_output
    nccl_path=HERE/'current-boot-training-size-NCCL-resume-20261009-readout-result-v1.json';nccl=read(nccl_path);sources.append(nccl_path)
    assert nccl['status']=='CURRENT_BOOT_NONZERO_BF16_COLLECTIVE_CONTROLS_SOURCE_AND_RESOURCES_PASS'
    current=next(c for c in nccl['cases'] if c['version']==3)
    assert current['nonzero_integer_BF16_checks']==504 and current['logged_P2P_CUMEM_links']==24
    isolated={r['actual_global_bytes']:r for r in current['rows'] if r['operation']=='all_gather_into_tensor'}
    dominant=Counter(2*r['output_elements'] for r in joined if r['operation']=='_allgather_base')
    reference=[];serial=0.
    for size,count in sorted(dominant.items()):
        row=isolated.get(size)
        if row:
            cost=count*row['median_max_rank_completion_seconds'];serial+=cost
            reference.append({'training_AG_full_output_bytes':size,'training_call_count':count,
                'isolated_current_median_completion_seconds':row['median_max_rank_completion_seconds'],
                'isolated_ideal_ring_payload_GB_per_second':row['ideal_ring_payload_GB_per_second'],
                'sum_isolated_median_times_seconds':cost})
        else:reference.append({'training_AG_full_output_bytes':size,'training_call_count':count,'exact_isolated_control':'ABSENT'})
    rs_near=next(r for r in current['rows'] if r['operation']=='reduce_scatter_tensor' and r['actual_global_bytes']==1572864)
    gpu_rows=[]
    for rank,p in enumerate(profiles):
        rs=[g for g in p['source_profile']['groups'] if 'nccl' in g['kernel_name'].lower() and 'ReduceScatter' in g['kernel_name']]
        gpu_rows.append({'rank':rank,'complete_update_seconds':p['timeline']['complete_update_trace_us']/1e6,
            'NCCL_union_seconds':p['timeline']['GPU_NCCL_union_us']/1e6,
            'ReduceScatter_named_kernel_count':sum(g['count'] for g in rs),
            'ReduceScatter_named_kernel_duration_sum_seconds':sum(g['CUDA_duration_us'] for g in rs)/1e6,
            'scope':'Actual names/duration diagnostics; not wire bytes. Duration sums, unions, host spreads and compute overlap must not be added or subtracted as a critical path.'})
    gen4=16e9*16*128/130/8;packed=old['same_update_packed_H2D_domain']['per_rank_bytes'];ring_ag=5*ag_input;ring_rs=5*rs_output
    proc={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            k,v=line.split(':',1);proc[k+'_bytes']=int(v.split()[0])*1024
    output=HERE/'sft31-all-six-collective-readiness-resume-20261009-result-v1.json'
    report={'status':'ALL_SIX_COLLECTIVE_CONTRACTS_AND_FIVE_CLOCK_BOUND_HOST_ENTRIES_ASSESSED',
        'all_six_same183_PG_sequence_Comms_ID_and_operation_size_contract':True,
        'histogram':[{'operation':k[0],'dtype':k[1],'input_elements':k[2],'output_elements':k[3],'count':count} for k,count in sorted(contracts[0].items())],
        'all_six_logical_byte_domains':{'per_rank_AG_local_input_bytes':ag_input,'per_rank_AG_global_output_bytes':ag_output,
            'per_rank_AG_other_rank_required_raw_payload_bytes':ring_ag,'all6_ideal_ring_AG_directed_payload_bytes':6*ring_ag,
            'per_rank_RS_input_bytes':rs_input,'per_rank_RS_output_bytes':rs_output,'per_rank_ideal_ring_RS_send_receive_bytes_each':ring_rs,
            'all6_ideal_ring_RS_directed_payload_bytes':6*ring_rs,'model':'Uniform original raw API domain; ring bytes modeled, never measured riser-wire bytes. Immutable frozen weights can avoid unused AG, so this is not a training-objective physical lower bound.'},
        'current_boot_isolated_AG_reference':{'exact_dominant_sizes':reference,'sum120_isolated_median_completion_seconds':serial,
            'comparison_limits':'Five synchronized samples after two warmups with nonzero integer BF16 patterns. Summed isolated costs are descriptive serial API reference, not a lower bound or expected speedup for overlapped training. Training kernel/protocol/SM readiness and hostpacked transfers differ; no direct subtraction from NCCL union.'},
        'current_boot_size_adjacent_RS_reference':{'training_padded_bytes_histogram':dict(Counter(2*r['input_elements'] for r in joined if r['operation']=='_reduce_scatter_base')),
            'control_global_bytes':rs_near['actual_global_bytes'],'control_median_seconds':rs_near['median_max_rank_completion_seconds'],
            'descriptive60x_control_median_seconds':60*rs_near['median_max_rank_completion_seconds'],
            'limit':'Size-adjacent1.572864MB control, not exact1.560960/1.435776MB training bucket or FP-gradient accuracy. Tiny transfer cost plus long training kernel lifetimes motivates readiness/synchronization investigation; CPU entries cannot prove GPU readiness or identify a causal straggler.'},
        'conditional_Gen4x16_endpoint_model':{'encoding_only_B_per_s':gen4,
            'AG_other_rank_payload_min_seconds':ring_ag/gen4,'AG_plus_packed_H2D_plus_ideal_RS_min_seconds':(ring_ag+packed+ring_rs)/gen4,
            'assumptions':'Only if these logical bytes cross one shared direction of the measured Gen4x16 endpoint, no alternate path/compression/remote preexisting values. Protocol/rootfabric/ACS/SM waiting add overhead. Changing unused frozen-weight ownership changes required bytes.'},
        'host_entry_clock_scope':{'ranks_with_earned_clock_header':[1,2,3,4,5],'common_baseTimeNanoseconds':clock_bases[0],
            'rank0_clock_header':'UNRETAINED_IN_EXISTING_RANK0_EXTRACTOR; no new raw rank0 trace read in this assessment',
            'CPU_entry_cross_rank_use':'Five same stated trace origins only. Allsix raw ts values retained but cross-rank0 normalization unqualified. These are CPU record_param_comms entry intervals, not completion of earlier GPU work.'},
        'host_entry_summaries':entry_groups,'source_bound_collective_host_records':joined,'actual_GPU_timing_diagnostics':gpu_rows,
        'original_all_six_strict95_gate':False,'original_all_six_verified_flow95_gate':False,
        'causal_GPU_readiness_or_wire_saturation_identified':False,'hardware_limit_proven':False,
        'next_decision':'Qualify row-only fullfactory startup independently. Preserve owner numerical gate false; gather current case1 local operands. For training communication bottleneck attribution, bind collective sequence to GPU enqueue stream/preceding-event readiness using actual launch/flow provenance; do not infer readiness from CPU entry time or subtract polling durations.',
        'source_sha256':{str(p):sha(p) for p in sources},
        'CPU':{'affinity':sorted(os.sched_getaffinity(0)),'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],**proc,
            'inherited_ru_maxrss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-START,
            'framework_imports':0,'GPU_calls':0,'new_raw_trace_reads':0,'tensor_reads':0}}
    write=output.open('x')
    with write as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'result':str(output),'sha256':sha(output),'AG_serial_reference_seconds':serial,
        'RS60_adjacent_reference_seconds':60*rs_near['median_max_rank_completion_seconds'],
        'host_entry_summaries':entry_groups,'CPU':report['CPU']}))


if __name__=='__main__':main()
