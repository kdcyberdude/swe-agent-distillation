"""Separate observed local service from conditional PP partition hypotheses."""
import json
from pathlib import Path

from prepare_partition import HERE,ROOT,save,sha


def analyze():
    phase_path = HERE/'MTP4_decode_profile_phase_analysis_v1.json'
    geometry_path = HERE/'MTP4_attention_geometry_CPU_v1.json'
    phase = json.loads(phase_path.read_text()); geometry = json.loads(geometry_path.read_text())
    costs = {(r['gpu'],r['scope']):r['mean_kernel_union_ms_per_call'] for r in phase['phase_costs']}
    global_cost = {gpu:sum(r['mean_ms_per_16_scope_calls'] for r in geometry['launch_geometry']
        if r['gpu'] == gpu and r['scope'] == 'target_forward' and r['grid'] == [3,4,1]) for gpu in range(6)}
    global_count = {gpu:sum(r['count'] for r in geometry['launch_geometry']
        if r['gpu'] == gpu and r['scope'] == 'target_forward' and r['grid'] == [3,4,1])//16 for gpu in range(6)}
    native = [12,12,8,9,7,12]
    observed = []
    for gpu,layers in enumerate(native):
        observed.append(dict(gpu=gpu,target_layers=layers,global_layers=global_count[gpu],
            target_kernel_union_ms=costs[gpu,'target_forward'],target_global_kernel_sum_ms=global_cost[gpu],
            other_target_ms_per_layer=(costs[gpu,'target_forward']-global_cost[gpu])/layers,
            global_ms_per_layer=global_cost[gpu]/global_count[gpu]))
    head,proposal = costs[5,'target_logits'],costs[5,'assistant_propose']
    assistant_global = sum(r['mean_ms_per_16_scope_calls'] for r in geometry['launch_geometry']
        if r['gpu'] == 5 and r['scope'] == 'assistant_propose' and r['grid'] == [3,4,1])
    config_path = ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'
    kinds = json.loads(config_path.read_text())['text_config']['layer_types']
    scenarios = []
    for partition in (native,[14,14,10,10,10,2]):
        assert sum(partition) == 60
        for global_factor in (1.,.5,.2):
            cursor,stages = 0,[]
            for row,layers in zip(observed,partition,strict=True):
                count = kinds[cursor:cursor+layers].count('full_attention'); cursor += layers
                value = layers*row['other_target_ms_per_layer'] + count*row['global_ms_per_layer']*global_factor
                if row['gpu'] == 5: value += head+proposal-assistant_global*(1-global_factor)
                stages.append(value)
            scenarios.append(dict(partition=partition,assumed_global_attention_factor=global_factor,
                conditional_local_service_ms=stages,largest_local_service_ms=max(stages)))
    report = dict(observed_target_service=observed,observed_GPU5_head_ms=head,
        observed_GPU5_inclusive_proposal_ms=proposal,observed_GPU5_proposal_first_global_ms=assistant_global,
        observed_GPU5_target_plus_head_plus_proposal_ms=costs[5,'target_forward']+head+proposal,
        conditional_scenarios=scenarios,candidate_partition_implemented=False,
        scope='Closed three-resident-request MTP4 trace,16target passes. Local kernel unions and separate global-kernel sums; additive GPU5 head/proposal service is a heuristic, not measured whole critical-path time. Native partition was balanced on prefill; last-rank MTP/head overhead is a separate decode load. Conditional target-layer redistribution holds measured per-rank nonglobal/per-global costs constant and ignores changed shapes/caches/architecture placement, prefill balance, communications, overlap, KV capacity and numerical quality. Factors.5/.2 are assumptions, not the measured actual-input operation gain transferred into a serving prediction. No hardware limit, throughput/MFU prediction or GPU successor is admitted from this model.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),phase_path,geometry_path,config_path)})
    save(HERE/'MTP4_stage_service_heuristic_CPU_v1.json',report)
    print(json.dumps(dict(observed_GPU5_target_plus_head_plus_proposal_ms=report['observed_GPU5_target_plus_head_plus_proposal_ms'],
        conditional_scenarios=scenarios)))


if __name__ == '__main__': analyze()
