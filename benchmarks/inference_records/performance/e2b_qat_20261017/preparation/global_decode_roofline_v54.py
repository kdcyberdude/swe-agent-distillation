"""Analytical global-decode KV bandwidth bound from retained operation inputs."""
from pathlib import Path
import json,hashlib
BASE=Path(__file__).resolve().parents[1];RAW=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit_path=BASE/'preparation/attention_operation_v32/native_original_raw_gate.json';audit=read(audit_path)
corrected=read(RAW/'prepared_actual_projection_attention_capture_v27/work/attention_FP64_rounding_budget_v31/audit.json')
assert sha(audit_path)==corrected['original_audit_sha256'] and audit['FP64_file_sha256']==corrected['FP64_file_sha256']
m=read(BASE/'runs_native_ram188_profile100_w240_m120_v40/20261017T212514Z-3edecd2e/measurement.json');report=[]
for arch,gpu,peak in [('sm120',0,209.5),('sm89',2,165.2)]:
 p=RAW/f'decode_native_3d_2d_{arch}_v48/work/results/results.json';result=read(p)
 c=next(c for c in result['cases'] if c['metadata']['sliding_window'][0]<0)
 reference=next(r for r in audit['cases'] if r['name']==c['name']);rows=reference['rows'];assert len(rows)==64
 total_valid_keys=2*sum(row+1 for row in rows);meta=c['metadata']
 valid_KV_bytes=2*2*meta['num_kv_heads']*meta['head_size']*total_valid_keys
 flops=4*meta['num_heads']*meta['head_size']*total_valid_keys
 millis=c['medians']['cuda_graph']['native']['evicted_256MiB'];bandwidth=m['hardware']['per_gpu'][str(gpu)]['memory_bandwidth_B_s']
 report.append(dict(arch=arch,gpu=gpu,result_sha256=sha(p),batch=128,valid_KV_bytes=valid_KV_bytes,useful_attention_FLOPs=flops,arithmetic_intensity_FLOPs_per_valid_KV_byte=flops/valid_KV_bytes,cold_graph_native3D_ms=millis,valid_KV_bytes_per_second=valid_KV_bytes/(millis/1000),observed_memory_clock_bus_peak_B_s=bandwidth,logical_bytes_over_clock_bus_peak_fraction=valid_KV_bytes/(millis/1000)/bandwidth,attention_only_memory_roofline_BF16_MFU_pct=100*(flops/valid_KV_bytes)*bandwidth/(peak*1e12)))
out=dict(original_FP64_audit_sha256=sha(audit_path),per_gpu=report,
 interpretation='The global decode operation already moves a lower-bound logical amount of independent BF16 KV close to clock/bus bandwidth. More independent requests scale KV bytes and FLOPs together; they do not raise this attention arithmetic intensity. This argues against expecting a2x full-model gain from replacing this global kernel alone.',
 limits='Analytical operation diagnostic, not a physical DRAM counter or a full-model/hardware ceiling. Valid KV bytes omit page padding, query/output, scratch and repeated loads.256MiB eviction and physically separate request pages reduce cache reuse; actual hierarchy effects remain. Full-model projection/prefill arithmetic intensity differs. Native loop also has measured late-host-submission gaps.',
 next='Test fixed-global heterogeneous batch assignment. Investigate verified multi-token decoding to reuse each KV read while preserving target sampling; first screen native ngram acceptance on retained outputs. Existing speculation rejection in the useful-FLOP observer stays until accepted/rejected-prefix accounting is proven.',
 sources=['https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html','https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/','https://arxiv.org/abs/2211.17192'])
(BASE/'preparation/global_decode_roofline_v54.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(report,indent=2))
