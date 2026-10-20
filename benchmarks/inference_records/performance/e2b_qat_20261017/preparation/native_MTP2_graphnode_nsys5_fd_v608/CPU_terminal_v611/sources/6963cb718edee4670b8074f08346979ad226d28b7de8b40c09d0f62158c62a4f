"""Prepare a shared24CPU native600s baseline with bounded long-call token evidence."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_b128_ram188_CPU_tokens_w240_m600_v64'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_b128_ram188_CPU_tokens_w240_m600_v64')
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
prior=BASE/'preparation/native_ram188_profile100_w240_m120_v40';spec,job=read(prior/'run_spec.json'),read(prior/'job.json')
assert '23 passed' in (BASE/'preparation/provider_token_trace_v63_full_CPU.txt').read_text()
assert '7 passed' in (BASE/'preparation/serving_CPU_observer_v63_CPU.txt').read_text()
assert '2 passed' in (BASE/'preparation/serving_CPU_discovery_v63_CPU.txt').read_text()
PREP.mkdir();ART.mkdir()
for name,h in spec['prepared_sources_sha256'].items():
 src=Path(spec['prepared'])/name;assert sha(src)==h
 dst=ART/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
for name in ('runtime.py','fork_worker.py'):shutil.copyfile(ROOT/'benchmarks/official_adk'/name,ART/name)
c=read(ART/'run-config.json');c.update(port=20664,minutes=14,observe_serving_cpu=True,trace_provider_token_ids=True)
flags=c['vllm_extra_args'];index=flags.index('--profiler-config');del flags[index:index+2]
assert '--profiler-config' not in flags and c['cpu_threads']==24 and c['memory_gib']==188
write(ART/'run-config.json',c)
spec.update(prepared=str(ART),records=str(BASE/'runs_native_b128_ram188_CPU_tokens_w240_m600_v64'),kernel_profile=False,measurement_seconds=600,
 user_policy='Native shared24CPU/API6/B128x6/P8192/RAM188/BF16 KV/original32K/adaptive17K state and original QAT checkpoint.240warm+600s; remove only Torch trace-profiler configuration, retain useful-step observer/Nsight DRAM/PCIe/NVML power/energy. Read owned serving-process CPU counters, cgroup and host process CPU clocks. Request/retain raw token IDs for at most one non-streamed >=8192-token prompt call per actor attempt, without changing sampling or output guard. Trace metadata overhead remains included. No CPU isolation, suffix plugin/draft model or speculation. This is a full native baseline and actual ADK token-corpus diagnostic, not a claim of50% or quality qualification.')
spec['prepared_sources_sha256']={n:sha(ART/n) for n in spec['prepared_sources_sha256']}
for name in spec['prepared_sources_sha256']:
 dst=PREP/'prepared_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,dst)
write(PREP/'run_spec.json',spec)
plan=dict(reason='Best clean native profile is22.08% over120seconds. Fixed-global heterogeneous batching lowers MFU;12/12CPU isolation lowers it to11.12%, so retain shared CPUs. Short profiler gaps are not whole-window bottleneck proof. Need600 post-warmup seconds without Torch tracing, actual server-vs-actor CPU attribution and real ADK long-call tokens before expensive speculative work.',
 intervention='Original native B128/API6/P8192/QAT/BF16/32K; shared24CPU/RAM188. Remove Torch trace configuration and its start request. Keep Nsight bandwidth and NVML power/energy over the same600s. Record CPU ticks only for original owned Docker processes with cgroup/birth-time guards; host process CPU uses its own clock. Per-process RSS overlaps shared pages.',
 token_evidence='Native return_token_ids is response metadata. Actual LiteLLM fixture preserves input IDs at response.prompt_token_ids and generated IDs at choices[0].provider_specific_fields.token_ids. Same exact sampling/tools/template parameters; clone extra_body before adding metadata flag. At most one eligible non-streamed >=8192-token prompt call per actor attempt. Retain invalid/missing/length-mismatched metadata with false coverage; do not retry or change actor output.',
 CPU='23 native-SDK runtime checks pass, including original context/output/compactor/evaluator behavior and two valid/invalid bounded token-trace cases. Seven CPU observer guards plus two launch-order/owned-PID discovery cases pass. Original affinity inheritance tests remain applicable; no affinity feature is enabled.',
 resources='One exclusiveGPU0-5/exclude6 job:24CPU/188GiB container/208GiB queue/1800s.240warm+600measured. No competing experiments during measurement. Preserve all task attempts, raw metadata, power/energy and all DRAM/PCIe witnesses.',
 qualification='All ten minute MFU bounds, absence of context/task errors, original useful work and hardware coverage must be inspected. Native sampler/precision unchanged. No practical accuracy loss allowance adopted; final matched quality non-inferiority remains unqualified. Trace capture does not enable speculation or alter the rejection guard in the useful-FLOP observer.')
write(PREP/'admission_decision.json',plan)
allowed={str(ROOT/p) for p in ['benchmarks/training_perf/inference_adk_qat_run.py','benchmarks/training_perf/test_inference_adk_qat_run.py','benchmarks/official_adk/fork_worker.py','benchmarks/tests/test_adk_fork_worker.py','benchmarks/training_perf/inference_adk_qat_fork_run.py','benchmarks/training_perf/test_inference_adk_qat_fork_run.py','benchmarks/official_adk/runtime.py','benchmarks/tests/test_official_adk_runtime.py']}
deltas=[p for p,h in job['source_sha256'].items() if sha(p)!=h];assert set(deltas)<=allowed
paths=[Path(p) for p in job['source_sha256']]
paths += [Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json']
paths += [BASE/'preparation'/n for n in ['provider_token_trace_v63_full_CPU.txt','serving_CPU_observer_v63_CPU.txt','serving_CPU_discovery_v63_CPU.txt','native_chat_token_ID_support_v58.txt','LiteLLM_native_token_ID_fixture_v61.txt','native_profiler_annotation_control_v64.txt']]
paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
job.update(label='adk-e2b-qat-native-b128-api6-ram188-CPU-tokens-w240-m600-20261017-v64',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],source_sha256={str(p):sha(p) for p in paths},decision=plan['reason']+' '+plan['resources']+' '+plan['qualification'])
validate(job);write(PREP/'job.json',job)
print('Prepared',PREP/'job.json','pins',len(job['source_sha256']))
