"""Relate the closed six-rank CUDA trace to actual singleton decode scheduling."""
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3

from prepare_partition import ROOT,HERE,sha,save


def analyze():
    audit=HERE/'decode_trace_closed_audit_v1.json';closed=json.loads(audit.read_text());assert closed['trace_screen_passed']
    spec=json.loads((HERE/'decode_trace_spec_v1.json').read_text());database=Path(closed['trace_files'][0]['path'])
    assert sha(database)==closed['trace_files'][0]['sha256'];run=database.parents[1]
    window=json.loads((run/'performance/window.json').read_text());steps=[json.loads(line) for line in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
    config_path=Path(spec['overrides']['model_dir'])/'config.json';config=json.loads(config_path.read_text());c=config['text_config']
    assert c['num_kv_shared_layers']==c['hidden_size_per_layer_input']==0 and c['num_hidden_layers']==60
    quant=config['quantization_config']['config_groups']['group_0']['weights'];assert quant['num_bits']==4 and quant['group_size']==32
    packed_bytes=.5+2/32;layer_bytes=[]
    for kind in c['layer_types']:
        full=kind=='full_attention';dim=c['global_head_dim'] if full else c['head_dim'];q=c['num_attention_heads']*dim
        kv=(c['num_global_key_value_heads'] if full else c['num_key_value_heads'])*dim
        raw_kv=kv*(1 if full and c['attention_k_eq_v'] else 2)
        layer_bytes.append(c['hidden_size']*(2*q+raw_kv+3*c['intermediate_size'])*packed_bytes)
    roofline=HERE/'weight_roofline_v1.json';assert sum(layer_bytes)==json.loads(roofline.read_text())['approximate_all_projection_weight_bytes']
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
        identity=connection.execute('SELECT id,uuid,name,busLocation FROM TARGET_INFO_GPU').fetchall()
        assert {gpu for gpu,uuid,name,bus in identity}==set(range(6))
        for gpu,uuid,name,bus in identity:assert uuid.removeprefix('GPU-')==spec['serving_gpu_uuids'][gpu].removeprefix('GPU-')
        epoch,origin=connection.execute('SELECT utcEpochNs,systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()
        offsets={k:(epoch-origin)-(window[k]['realtime_ns']-window[k]['monotonic_ns']) for k in ('start_clocks','cleanup_before')}
        assert all(abs(v)<100_000 for v in offsets.values())
        begin,end=connection.execute('SELECT min(start),max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
        contexts=connection.execute('SELECT n.globalTid,count(*),coalesce(n.text,s.value) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE coalesce(n.text,s.value) LIKE "execute_context%" GROUP BY n.globalTid,coalesce(n.text,s.value)').fetchall()
        assert len(contexts)==6 and all(count==32 for tid,count,text in contexts)
        strings=dict(connection.execute('SELECT id,value FROM StringIds'));raw={gpu:[] for gpu in range(6)}
        for gpu,start,stop,name in connection.execute('SELECT deviceId,start,end,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL'):raw[gpu].append((start,stop,strings[name]))
        metadata=dict(connection.execute('SELECT name,value FROM META_DATA_EXPORT'))
    host_begin,host_end=origin+begin,origin+end
    inside=[r for r in steps if host_begin<=r['monotonic_ns']<=host_end]
    surrounding=[r for r in steps if host_begin-50_000_000<=r['monotonic_ns']<=host_end+50_000_000]
    assert inside and surrounding
    assert all(r['phase']=='isolated6' and r['isolated'] and r['total_tokens']==1 and len(r['scheduled'])==1 and r['running']==6 and r['waiting']==0 and r['pipeline_batches']==7 for r in surrounding)
    rows=[]
    for gpu in range(6):
        kernels=raw[gpu];marlin=[(b-a) for a,b,name in kernels if name.startswith('void marlin::Marlin<')]
        attention=[b-a for a,b,name in kernels if name=='kernel_unified_attention'];head=[b-a for a,b,name in kernels if 'gemvx::kernel' in name]
        assert len(marlin)==32*10*4 and len(attention)==32*10 and len(head)==(32 if gpu==5 else 0)
        marlin_ms=sum(marlin)/1e6;head_ms=sum(head)/1e6;traffic=sum(layer_bytes[gpu*10:(gpu+1)*10])
        inventory=closed['trace_inventory']['per_device'][str(gpu)]
        rows.append(dict(gpu=gpu,architecture='RTX5090' if gpu in (0,1,5) else 'RTX4090',complete_steps=32,layers=10,
            Marlin_ms_per_step=marlin_ms/32,attention_ms_per_step=sum(attention)/32e6,output_GEMV_ms_per_step=head_ms/32,
            non_NCCL_kernel_union_ms_per_step=inventory['non_NCCL_union_ms']/32,
            NCCL_union_fraction_of_device_span=inventory['NCCL_union_ms']/inventory['span_ms'],
            conditional_minimum_projection_weight_GB_s=traffic*32/(marlin_ms/1000)/1e9))
    path=HERE.parent/'decode_trace_stage_costs.csv'
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(completed=True,trace_audit_sha256=sha(audit),trace_sha256=sha(database),schema_version=metadata['EXPORT_SCHEMA_VERSION'],actual_GPU_identity=identity,
        empirical_clock_alignment=dict(Nsight_target_clock_vs_host_monotonic_epoch_offset_difference_ns=offsets,maximum_allowed_difference_ns=100_000,
            method='Compare Nsight utcEpochNs-systemClockNs with independent host realtime_ns-monotonic_ns anchors bracketing the campaign. This identifies the matching local clock domain empirically; no clock-source assumption from a table name.'),
        capture=dict(global_kernel_span_ms=(end-begin)/1e6,host_monotonic_begin_ns=host_begin,host_monotonic_end_ns=host_end,
            complete_layer_passes_per_device=32,NVTX_context_counts=contexts,scheduler_steps_inside=len(inside),scheduler_steps_within_50ms=len(surrounding),
            scheduled_query_sizes=dict(Counter(r['total_tokens'] for r in surrounding)),all_surrounding_steps_native_singleton_decode_with_six_running_requests=True,
            boundary_note='Front-end scheduling and staggered pipeline execution have different boundaries:30 scheduler records are inside the global GPU span and32 within±50ms. Each GPU independently contains1280 Marlin projections and320 attention calls, exactly32 complete10-layer passes. NVTX generation numbering is not interpreted as a batch-size label.'),
        stage_costs=rows,output_GEMV_logical_BF16_weight_bytes=2*c['hidden_size']*c['vocab_size'],
        interpretation='The three4090 stages spend approximately twice the5090 time in the same number of native Marlin projection calls. GPU5 additionally executes one BF16 GEMV per step, attributed to the native vocabulary head by its exclusive last-stage placement/model source and32 calls; CUPTI argument shapes were not captured. NCCL kernels overlap other work and may spin: their summed durations are not communication transfer costs or useful MFU.',
        traffic_caution='Conditional projection weight rates divide minimum logical INT4+BF16/group32 weight bytes by summed Marlin time. They are not measured DRAM bandwidth, omit runtime packed-K-to-V duplication/other traffic and assume no material cross-step cache reuse. Use retained hardware counters for DRAM/PCIe observations.',
        decision='Do not tune RMSNorm or equate GPU busy with compute saturation based on this trace. Prepare phase-aware pipeline/replica memory feasibility from these costs before another GPU candidate; retain all original no-loss and600s gates. A prefill-balanced partition is not automatically decode-balanced because the final stage also has the vocabulary head.',
        sustained_MFU_qualified=False,full_quality_qualified=False,
        documentation=dict(url='https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html',scope='Official schema documents systemClockNs as target system-clock time and UUID identity columns. Installed3.28.0 schema was inspected directly; current online schema is newer.'),
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),config_path,roofline,run/'performance/window.json',run/'request_pipeline_steps.jsonl',path)})
    save(HERE/'decode_trace_analysis_v1.json',result);print(json.dumps(dict(global_span_ms=result['capture']['global_kernel_span_ms'],steps=32,clock_offset_errors_ns=offsets,stages=rows)))


if __name__=='__main__':analyze()
