"""Fit a conditional layer-cost model to the closed original near32K control."""
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import weighted


def plan():
    counter_path=HERE/'long_context_native_stage_counters_v2.json';counters=json.loads(counter_path.read_text())
    spec=json.loads((HERE/'long_context_spec_v2.json').read_text());model=Path(spec['overrides']['model_dir'])
    config_path=model/'config.json';config=json.loads(config_path.read_text())['text_config'];kinds=config['layer_types']
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-original-near32k-isolated-screen-20261018-v2'
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);csv_path=run/'performance/boards.csv'
    begin,end=counters['begin_monotonic'],counters['end_monotonic']
    with csv_path.open() as stream:rows=list(csv.DictReader(stream))
    clocks=[];active=[]
    for gpu,uuid in enumerate(spec['serving_gpu_uuids']):
        points=[(float(r['monotonic_seconds']),float(r['sm_clock_mhz'])) for r in rows if r['uuid']==uuid and r['sm_clock_mhz']]
        clock=weighted(points,begin,end)['mean'];clocks.append(clock)
        active.append(counters['per_gpu'][str(gpu)]['SMs Active [Throughput %]']['integral']/100)
    # Active-SM seconds times interval mean clock is an approximate cycle proxy,
    # not an event-level execution-time or arithmetic-throughput measurement.
    cycles=[a*c for a,c in zip(active,clocks)]
    full_counts=[sum(k=='full_attention' for k in kinds[gpu*10:(gpu+1)*10]) for gpu in range(6)]
    assert full_counts==[1,2,2,1,2,2]
    def fit(one,two):
        delta=two-one;local=(one-delta)/10;full=local+delta
        assert local>0 and full>0
        return dict(sliding_attention=local,full_attention=full)
    coefficients=dict(SM120=fit(cycles[0],cycles[1]),SM89=fit(cycles[3],(cycles[2]+cycles[4])/2))
    arch=['SM120','SM120','SM89','SM89','SM89','SM120']
    fixed=[0.]*6;fixed[5]=max(0.,cycles[5]-(8*coefficients['SM120']['sliding_attention']+2*coefficients['SM120']['full_attention']))
    def cost(gpu,start,end):return (sum(coefficients[arch[gpu]][k] for k in kinds[start:end])+fixed[gpu])/clocks[gpu]
    dp={(0,0):(0.,[])}
    for gpu in range(6):
        for end in range(gpu+1,60-(5-gpu)+1):
            candidates=[]
            for start in range(gpu,end):
                previous=dp.get((gpu,start))
                if previous is not None:candidates.append((max(previous[0],cost(gpu,start,end)),previous[1]+[end-start]))
            if candidates:dp[gpu+1,end]=min(candidates)
    bottleneck,counts=dp[6,60];assert sum(counts)==60 and all(n>0 for n in counts)
    with (model/'model.safetensors').open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(size))
    layer_bytes=[0]*60
    for name,value in header.items():
        match=re.match(r'model\.language_model\.layers\.(\d+)\.',name)
        if match:layer_bytes[int(match.group(1))]+=value['data_offsets'][1]-value['data_offsets'][0]
    embed=header['model.language_model.embed_tokens.weight'];embedding_bytes=embed['data_offsets'][1]-embed['data_offsets'][0]
    stages=[];start=0
    for gpu,count in enumerate(counts):
        end=start+count;full=sum(k=='full_attention' for k in kinds[start:end]);local=count-full
        # K and V caches remain distinct: K has learned norm+RoPE, V has unweighted norm.
        kv_per_request=(full*32768*4*512+local*1024*16*256)*2*2
        weights=sum(layer_bytes[start:end])+(embedding_bytes if gpu in (0,5) else 0)
        stages.append(dict(gpu=gpu,start_layer=start,end_layer_exclusive=end,layers=count,full_layers=full,sliding_layers=local,
            estimated_active_SM_seconds=cost(gpu,start,end),checkpoint_layer_and_embedding_bytes=weights,
            conservative_6request_BF16_KV_bytes_at32768=6*kv_per_request,
            scope='Checkpoint tensor bytes exclude runtime/allocator/Marlin duplicate packedK-toV layout and workspace; KV is logical original BF16/local-window footprint, not actual cache admission.'))
        start=end
    baseline=max(cost(gpu,gpu*10,(gpu+1)*10) for gpu in range(6))
    result=dict(completed_CPU_plan=True,GPU_jobs_admitted=0,candidate_partition=counts,stages=stages,
        measured_native_active_SM_seconds=active,measured_mean_SM_clock_MHz=clocks,cycle_proxy_coefficients=coefficients,
        fixed_last_stage_cycle_proxy=fixed[5],conditional_bottleneck_gain=baseline/bottleneck,
        scope='Prospective minimax partition fitted to one closed28.694s near32K native control. Full/sliding layers modeled separately onSM120/SM89 using active-SMseconds times meanNVMLclock. Occupancy is not latency, cycles product is approximate, head/nonlayer work is residual, and new partition can alter caching/communication/kernel results. No measured gain, numerics/quality, sustained MFU, or memory admission proof. Canonical sixUUIDorder/TP1PP6/QAT/BF16 remain. Original two-cache K/V semantics retained.',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (counter_path,csv_path,config_path,Path(__file__).resolve())})
    (HERE/'heterogeneous_pp_plan_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(partition=counts,conditional_gain=baseline/bottleneck,stages=stages),indent=2))
    return result


if __name__=='__main__':plan()
