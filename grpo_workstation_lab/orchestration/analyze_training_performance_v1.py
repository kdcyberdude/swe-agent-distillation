"""Read saved K6 inputs/timings and estimate scheduling and KV-copy traffic.

No GPU calls, framework imports, or benchmark launches. Proxy costs are not MFU
or predicted wall time. --output creates a new report and refuses overwrites.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'


def kv_traffic(length, q_heads, kv_heads, dim, window, tile=1024):
    groups = q_heads // kv_heads
    kv_chunk = max(1, 4 // groups)
    old_bytes = flushes = 0
    for head in range(0, kv_heads, kv_chunk):
        heads = min(kv_chunk, kv_heads-head)
        q_chunks = (heads*groups+3)//4
        for start in range(0,length,tile):
            end = min(start+tile,length)
            begin = 0 if window is None else max(0,start-window+1)
            old_bytes += 2*heads*(end-begin)*dim*4*q_chunks
        flushes += 2
    new_bytes = 2*kv_heads*length*dim*4
    return {'original_KV_copy_bytes':old_bytes,'candidate_KV_copy_bytes':new_bytes,
        'copy_volume_ratio':old_bytes/new_bytes,'candidate_KV_flushes':flushes,
        'maximum_device_accumulator_bytes':2*min(kv_chunk,kv_heads)*length*dim*4}


def scheduling(lengths):
    rows = [lengths[i:i+6]+[2]*(6-len(lengths[i:i+6])) for i in range(0,len(lengths),6)]
    return {'rounds':len(rows),'sum_round_max_lengths':sum(max(row) for row in rows),
        'sum_round_max_squared_lengths':sum(max(row)**2 for row in rows),
        'maximum_round_total_tokens':max(map(sum,rows))}


def analyze(rollouts_path, log_path, timeline_path):
    raw = rollouts_path.read_bytes()
    group = json.loads(raw)
    lengths = [len(segment['input_ids']) for rollout in group for segment in rollout['segments']]
    current,bucketed = scheduling(lengths),scheduling(sorted(lengths,reverse=True))
    rounds = {}
    for line in log_path.read_text().splitlines():
        # Multiple ranks may print on the same line; retain each complete JSON event.
        decoder = json.JSONDecoder()
        offset = 0
        while (offset := line.find('{',offset)) != -1:
            try:event,used = decoder.raw_decode(line[offset:])
            except json.JSONDecodeError:
                offset += 1
                continue
            offset += used
            if event.get('event') == 'engineering_backward_round_complete':
                rounds.setdefault(event['round'],{})[event['rank']] = event['elapsed_seconds']
    completed = {str(i):max(values.values()) for i,values in sorted(rounds.items()) if len(values) == 6}
    sample = json.loads(timeline_path.read_text().splitlines()[-1])
    config = json.loads((ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json').read_text())['text_config']
    traffic = {}
    for kind,dim,kv_heads,window in (
        ('full_attention',config['global_head_dim'],config['num_global_key_value_heads'],None),
        ('sliding_attention',config['head_dim'],config['num_key_value_heads'],config['sliding_window'])):
        traffic[kind] = {**kv_traffic(32768,config['num_attention_heads'],kv_heads,dim,window),
            'layer_count':config['layer_types'].count(kind)}
    original = sum(row['original_KV_copy_bytes']*row['layer_count'] for row in traffic.values())
    candidate = sum(row['candidate_KV_copy_bytes']*row['layer_count'] for row in traffic.values())
    ids = json.loads((ROOT/'benchmarks/task_ids.json').read_text())
    task = group[0]['task_id']
    return {'kind':'training_performance_side_analysis_v1','utc':datetime.now(timezone.utc).isoformat(),
        'observations':{'task_id':task,'task_number':ids.index(task)+1,'rollouts':len(group),
            'real_segments':len(lengths),'action_tokens':sum(sum(s['action_mask']) for r in group for s in r['segments']),
            'processed_input_tokens':sum(lengths),'maximum_segment_tokens':max(lengths),
            'rollouts_path':str(rollouts_path),'rollouts_sha256':hashlib.sha256(raw).hexdigest(),
            'complete_backward_round_max_seconds':completed,'saved_resource_sample':sample},
        'analytical_estimates':{'current_schedule':current,'length_bucketed_schedule':bucketed,
            'linear_round_max_cost_reduction_fraction':1-bucketed['sum_round_max_lengths']/current['sum_round_max_lengths'],
            'peak_concurrent_tokens_change_fraction':bucketed['maximum_round_total_tokens']/current['maximum_round_total_tokens']-1,
            'attention_KV_traffic_at_32768':traffic,
            'all_layers_original_KV_copy_GiB_per_rank':original/1024**3,
            'all_layers_candidate_KV_copy_GiB_per_rank':candidate/1024**3,
            'all_layers_KV_copy_volume_ratio':original/candidate},
        'limits':['No CUDA execution of the new candidate.',
            'Copy estimates cover K/V gradient accumulation only; exclude Q, saved activations, weights and collectives.',
            'Length bucketing can increase concurrent activation memory and requires a fresh memory measurement.',
            'Round-max proxies do not model heterogeneous GPU speed, action counts, communication or fixed costs.',
            'GPU utilization is not MFU. Model FLOPs and hardware peaks have not been measured here.',
            'CPU gradient equality does not establish CUDA equality, actor parity, quality, or end-to-end speedup.'],
        'next_GPU_gate':['On one leased 5090 and one leased 4090, compare old/new component gradients and CUDA time.',
            'Measure peak allocated/reserved/device memory and fallback frequency at real and target lengths.',
            'Qualify full factory at 32768 combined before a separately admitted K6 update.',
            'Compare identical real K6 input with bucketed scheduling using step time and host/GPU peaks.',
            'Only then assess a 3x5090 learner plus 3x4090 actor split; fit and throughput remain unproved.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollouts',type=Path,default=LAB/'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json')
    parser.add_argument('--log',type=Path,default=LAB/'experiments/K6ENGINEERINGUPDATE26B/unit.log')
    parser.add_argument('--timeline',type=Path,default=LAB/'experiments/K6ENGINEERINGUPDATE26B/parent_actual_cgroup_RAM_GPU_continuation_timeline_v2.jsonl')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    text = json.dumps(analyze(args.rollouts,args.log,args.timeline),indent=2)+'\n'
    if args.output:
        with args.output.open('x') as stream:stream.write(text)
    else:print(text,end='')


if __name__ == '__main__':
    main()
