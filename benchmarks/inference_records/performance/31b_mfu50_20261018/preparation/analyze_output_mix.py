"""Conditional output-length sensitivity and current BF16-KV bandwidth model."""
import json
from pathlib import Path

from prepare_partition import HERE,sha,save
from inference_adk_flops import coefficients,request_flops
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


def analyze():
    spec_path=HERE/'cast_sustained_diagnostic_spec_v1.json';spec=json.loads(spec_path.read_text())
    config_path=Path(spec['overrides']['model_dir'])/'config.json';config=json.loads(config_path.read_text());c=config['text_config']
    proof_path=HERE/'cast_sustained_diagnostic_closed_audit_v1.json';proof=json.loads(proof_path.read_text());rates=proof['server_phase_rates']
    assert c['model_type']=='gemma4_text' and c['num_kv_shared_layers']==0 and c['num_hidden_layers']==60
    prompt=31489;ledger=coefficients(config);peak=sum(BF16_FP32_ACCUM_TFLOPS)*10**12;scenarios=[]
    for generated in (11,128,512,1024):
        assert prompt+generated<=32768
        work=request_flops(ledger,prompt,0,generated)
        prefill=prompt/rates['prefill_tokens_per_server_prefill_second'];decode=(generated-1)/rates['decode_queries_excluding_first_per_server_decode_second']
        scenarios.append(dict(prompt_tokens=prompt,generated_tokens=generated,useful_FLOPs=work['total'],
            conditional_server_prefill_seconds=prefill,conditional_server_decode_seconds=decode,
            conditional_phase_only_MFU_pct=100*work['total']/((prefill+decode)*peak)))
    # Full attention uses distinct normalized/rotated K and V cache entries even
    # though its raw projection is shared. Do not halve the represented KV bytes.
    start=0;stages=[];position=prompt
    for index,count in enumerate(spec['pp_layer_partition']):
        cache_bytes=0
        for kind in c['layer_types'][start:start+count]:
            full=kind=='full_attention';heads=c['num_global_key_value_heads'] if full else c['num_key_value_heads']
            dim=c['global_head_dim'] if full else c['head_dim'];keys=position+1 if full else min(position+1,c['sliding_window'])
            cache_bytes+=2*heads*dim*2*keys
        device=proof['fixed_window_hardware']['per_gpu'][str(index)];bandwidth=device['memory_bandwidth_B_s']
        stages.append(dict(physical_GPU=index,uuid=device['uuid'],layers=count,represented_BF16_KV_bytes_per_query=cache_bytes,
            installed_memory_bandwidth_normalizer_B_s=bandwidth,conditional_KV_only_queries_per_second=bandwidth/cache_bytes))
        start+=count
    assert start==60
    decode_work=request_flops(ledger,prompt,0,2)['total']-request_flops(ledger,prompt,0,1)['total']
    ideal_rate=min(s['conditional_KV_only_queries_per_second'] for s in stages)
    result=dict(completed=True,GPU_devices=0,model_startups=0,measured_phase_rates=rates,conditional_output_scenarios=scenarios,
        per_stage_BF16_KV=stages,represented_total_KV_bytes_per_query=sum(s['represented_BF16_KV_bytes_per_query'] for s in stages),
        useful_FLOPs_per_first_decode_query=decode_work,conditional_current_partition_KV_only_queries_per_second=ideal_rate,
        conditional_current_partition_KV_only_decode_MFU_pct=100*ideal_rate*decode_work/peak,
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),spec_path,config_path,proof_path)},
        scope='Analytical sensitivity only, not measured long-output performance or an impossibility proof. '
              'Output scenarios hold observed phase rates constant and omit client/tool overhead; actual rates and answers can change with length. '
              'KV model assumes every represented separate BF16 K/V value is read once from HBM per query and treats each GPU as ideally bandwidth saturated. '
              'It ignores weights/head/communication and also ignores L2 retention, reuse, compression, reconstruction and alternative algorithms. '
              'Installed memory normalizers are not measured achieved bandwidth. Do not claim a universal hardware ceiling or count redundant work as useful FLOPs. '
              'The51.31% short-reply near32K measurement does not establish native-agent or long-reply50% MFU; no workload, quality tolerance or goal is changed.')
    save(HERE/'output_length_and_KV_sensitivity_CPU_v1.json',result)
    print(json.dumps(dict(scenarios=scenarios,conditional_KV_only_decode_MFU_pct=result['conditional_current_partition_KV_only_decode_MFU_pct'])))


if __name__=='__main__':analyze()
