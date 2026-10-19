"""Prepare a fixed-global768 native ADK scheduling diagnostic."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_b192_64_global768_profile100_w240_m120_v51'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_b192_64_global768_profile100_w240_m120_v51')
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
prior=BASE/'preparation/native_ram188_profile100_w240_m120_v40'
spec,job=read(prior/'run_spec.json'),read(prior/'job.json')
assert '16 passed' in (BASE/'preparation/heterogeneous_batch_CPU_v51.txt').read_text()
assert '6 passed' in (BASE/'preparation/heterogeneous_batch_validation_CPU_v51.txt').read_text()
assert read(prior/'closed_audit.json')['source_pins_verified']==66
PREP.mkdir();ART.mkdir()
for name,h in spec['prepared_sources_sha256'].items():
    src=Path(spec['prepared'])/name;assert sha(src)==h
    dst=ART/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
c=read(ART/'run-config.json');c['port']=20651
flags=c['vllm_extra_args'];assert flags[flags.index('--max-num-seqs')+1]=='128';flags[flags.index('--max-num-seqs')+1]='192'
write(ART/'run-config.json',c)
layout=[192,192,64,64,64,192];assert sum(layout)==768
spec.update(prepared=str(ART),records=str(BASE/'runs_native_b192_64_global768_profile100_w240_m120_v51'),batch_size_per_gpu=192,batch_sizes_per_gpu=layout,
 user_policy='Same native QAT/API6/P8192/BF16 KV/32K/adaptive17K/240warm+120s/profile100/24CPU/RAM188. Preserve global768 actor lanes; assign192 to each5090 and64 to each4090. Native uniform max_num_seqs192 is only capacity. Preserve original prepared V40 fork worker (default priority0), input/submission and sampling. No custom attention/arithmetic change. Native graph shapes may differ; this is a provisional performance diagnostic, without quality or sustainedMFU promotion.')
spec['prepared_sources_sha256']={n:sha(ART/n) for n in spec['prepared_sources_sha256']}
for name in spec['prepared_sources_sha256']:
    dst=PREP/'prepared_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,dst)
write(PREP/'run_spec.json',spec)
policy=dict(reason='Original V40: median110-118 queries/step;5090 KV means32-38%,4090 means61-74%, no preemptions. The5090s complete more decode steps but carry low arithmetic intensity. Shift fixed-global768 concurrency toward their measured speed/VRAM without adding actor memory demand. Real dynamic ADK is required to observe graph shape, KV and CPU effects; operation timings cannot predict this.',
 layout_physical_GPU0_to_5=layout,global_lanes=768,native_sequence_limit=192,resources='24CPU/188GiB container/208GiB queue/exclusiveGPU0-5/exclude6/1800s',
 quality='Original checkpoint/prompt/submission/sampling/KV precision. Different native batch shapes are not presumed byte-identical or quality-qualified. Final matched statistical quality remains required.',
 source_note='Prepared V40 fork_worker bytes are preserved. Current root fork-worker niceness tests are archived as source evidence but not substituted into the prepared runtime. The only executable host-driver change accepts and validates six lane counts.',
 bound='One240warm+120s profiled diagnostic; original useful step counters, completed generation, power/energy and all DRAM/PCIe witnesses plus compaction/task errors. Stop/retain failed or slower attempts. No600second or50% claim.')
write(PREP/'admission_decision.json',policy)
allowed={str(ROOT/p) for p in ['benchmarks/training_perf/inference_adk_qat_run.py','benchmarks/training_perf/test_inference_adk_qat_run.py','benchmarks/official_adk/fork_worker.py','benchmarks/tests/test_adk_fork_worker.py']}
deltas=[p for p,h in job['source_sha256'].items() if sha(p)!=h];assert set(deltas)<=allowed
paths=[Path(p) for p in job['source_sha256']]
paths += [Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json',BASE/'preparation/heterogeneous_batch_CPU_v51.txt',BASE/'preparation/heterogeneous_batch_validation_CPU_v51.txt',BASE/'preparation/native_token_budget_occupancy_v50.json',BASE/'preparation/launch_gap_v49_readout.json',BASE/'preparation/native_decode_3d_2d_v48/readout.json']
paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
job.update(label='adk-e2b-qat-native-b192-64-global768-api6-p8192-ram188-profile100-20261017-v51',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],source_sha256={str(p):sha(p) for p in paths},decision=policy['reason']+' '+policy['bound'])
validate(job);write(PREP/'job.json',job)
print('Prepared',PREP/'job.json','pins',len(job['source_sha256']))
