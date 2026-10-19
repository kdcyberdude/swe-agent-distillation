"""Conditional packed-weight roofline; not a measured bandwidth or MFU result."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[5]
HERE=Path(__file__).resolve().parent
baseline=HERE/'qualified_baseline_first_principles_v1.json'
reference=ROOT/'benchmarks/training_perf/references.json'
model=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'
ledgerpath=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/ten_minute/readout10_31b_qualified_native_v1.json'
r=json.loads(reference.read_text());ledger=json.loads(ledgerpath.read_text())['model_matrix_ledger']
group=json.loads(model.read_text())['quantization_config']['config_groups']['group_0']['weights']
assert group['group_size']==32 and group['num_bits']==4 and group['symmetric']
# Original safetensors header: down_proj.weight_scale BF16[5376,672],
# tied embed_tokens.weight BF16[262144,5376]. No full tensor was loaded.
bytes_per_weight=group['num_bits']/8+2/group['group_size']
intensity=2/bytes_per_weight
quantized_weight_bytes=ledger['projections_per_query']/2*bytes_per_weight
head_weight_bytes=ledger['head_per_sample']  # 2 bytes per BF16 weight, two FLOPs per weight.
rows=[]
for name in ['RTX 5090','RTX 4090']:
    g=r['gpus'][name];peak=g['dense_bf16_fp32_acc_tflops']*1e12;bw=g['vram_gb_s']*1e9
    rows.append(dict(model=name,published_memory_bandwidth_GB_s=g['vram_gb_s'],
        reference_peak_TFLOPs=peak/1e12,
        ideal_B1_quantized_projection_reference_MFU_pct=100*intensity*bw/peak,
        ideal_weight_reuse_batch_for50pct=math.ceil(.5*peak/(intensity*bw))))
serial_seconds=quantized_weight_bytes*.5/(1792e9)+quantized_weight_bytes*.5/(1008e9)+head_weight_bytes/(1792e9)
result=dict(completed=True,promoted=False,packed_weight_plus_scale_bytes_per_element=bytes_per_weight,
    B1_quantized_projection_FLOPs_per_weight_byte=intensity,
    approximate_all_projection_weight_bytes=quantized_weight_bytes,BF16_output_head_weight_bytes=head_weight_bytes,
    per_architecture=rows,conditional_equal10layer_PP6_serial_weight_seconds_per_token=serial_seconds,
    conditional_equal10layer_PP6_weight_only_tokens_per_second=1/serial_seconds,
    scope='Ideal lower traffic assumes one int4 weight plus one BF16/group32 scale load per represented projection weight, '
        'perfect reuse across a batch, published DRAM bandwidth and no material cross-step weight-cache reuse. '
        'Ignores KV/activation traffic, dequantization, scalar work, communication, launches and synchronization. '
        'B1 PP6 time assumes serialized equal10-layer stages: half the projection weights on5090s, half on4090s, '
        'plus original BF16 output head onGPU5. These are conditional roofline estimates, not observed saturation '
        'or whole-model hardware limits. Batch thresholds concern projections only and are necessary in this '
        'idealized traffic model, not sufficient for50% overall MFU. Request-isolated B1 overlap can reduce '
        'pipeline bubbles but cannot establish high per-GPU decode MFU through weight reuse.',
    sources=r['sources'][:3],source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [reference,model,ledgerpath,Path(__file__).resolve()]})
(HERE/'weight_roofline_v1.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['scope','source_sha256','sources']},indent=2))
