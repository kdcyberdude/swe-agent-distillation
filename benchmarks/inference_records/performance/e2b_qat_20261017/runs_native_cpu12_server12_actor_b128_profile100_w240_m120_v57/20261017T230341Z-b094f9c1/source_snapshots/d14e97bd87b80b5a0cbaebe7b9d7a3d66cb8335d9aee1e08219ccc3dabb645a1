"""Prepare one native-only fixed24CPU serving/actor isolation comparison."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_cpu12_server12_actor_b128_profile100_w240_m120_v57'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_cpu12_server12_actor_b128_profile100_w240_m120_v57')
def read(p):return json.loads(p.read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
prior=BASE/'preparation/native_ram188_profile100_w240_m120_v40';spec,job=read(prior/'run_spec.json'),read(prior/'job.json')
assert '16 passed' in (BASE/'preparation/CPU_isolation_v57_CPU.txt').read_text()
assert '4 passed' in (BASE/'preparation/CPU_isolation_host_v57_CPU.txt').read_text()
PREP.mkdir();ART.mkdir()
for name,h in spec['prepared_sources_sha256'].items():
 src=Path(spec['prepared'])/name;assert sha(src)==h
 dst=ART/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
shutil.copyfile(ROOT/'benchmarks/official_adk/fork_worker.py',ART/'fork_worker.py')
c=read(ART/'run-config.json');c.update(port=20657,isolate_actor_cpus=True)
write(ART/'run-config.json',c)
spec.update(prepared=str(ART),records=str(BASE/'runs_native_cpu12_server12_actor_b128_profile100_w240_m120_v57'),
 user_policy='One native-only CPU scheduling intervention versusV40: same24 admitted physical CPUs, B128x6/API6/P8192/RAM188/240warm+120s/profile100/BF16 KV/checkpoint/compaction/sampling. Existing owned serving TIDs use first12 admitted CPUs; preload parent, isolated actors/tools and host task/collector threads use the remaining12. No shared physical cores or extra CPU/priority elevation. Record/verify actual owned server TIDs and actor/tool inherited CPU masks. Preserve every failure; no arithmetic or quality/sustainedMFU promotion.')
spec['prepared_sources_sha256']={n:sha(ART/n) for n in spec['prepared_sources_sha256']}
for name in spec['prepared_sources_sha256']:
 dst=PREP/'prepared_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,dst)
write(PREP/'run_spec.json',spec)
plan=dict(reason='Original V40 short traces have49-51% of5090 span before matching host submission; enclosing execute scopes cover only0.4-0.6ms of the largest400-600ms gaps. Root cause is unproven. Nice5 did not improve MFU. Fixed-global heterogeneous batching lowers MFU despite better completed-generation rate, and an offline native ngram screen gives only1.40 conditional tokens/pass. Test physical CPU isolation before larger model/kernel changes.',
 intervention='Keep24 distinct admitted physical cores. Verify the owned container PID1 is /reproduction/runtime.py serve, pin existing server threads to the first12, verify all visible live TIDs, and confine preload parent/actor/tool descendants plus host task work to the other12. Save actual masks and restore the host controller afterwards.',
 CPU='17 distinct CPU/process cases pass: actual three-thread affinity application to a fixture-selected owned subprocess, host-namespace refusal, actual actor/tool inherited affinity, parent restoration/priority/isolation/deadlines, invalid masks, and host launch ordering/restoration. Docker namespace/PID evidence must still be verified in the actual run.',
 resource='ExclusiveGPUs0-5,exclude6;24CPU/188GiB container/208GiB queue/1800s. Original240warm+120profiled interval with100-step trace; all original useful step, power/energy, DRAM/PCIe, context/error and completion records.',
 scope='No precision/arithmetic/model/input/submission/output-budget change. CPU mask effects are measured on dynamic ADK work, without a causal fixed-input speedup assumption or quality/600second qualification.')
write(PREP/'admission_decision.json',plan)
allowed={str(ROOT/p) for p in ['benchmarks/training_perf/inference_adk_qat_run.py','benchmarks/training_perf/test_inference_adk_qat_run.py','benchmarks/official_adk/fork_worker.py','benchmarks/tests/test_adk_fork_worker.py','benchmarks/training_perf/inference_adk_qat_fork_run.py','benchmarks/training_perf/test_inference_adk_qat_fork_run.py']}
deltas=[p for p,h in job['source_sha256'].items() if sha(p)!=h];assert set(deltas)<=allowed
paths=[Path(p) for p in job['source_sha256']]
paths += [Path(__file__),PREP/'run_spec.json',PREP/'admission_decision.json',BASE/'preparation/CPU_isolation_v57_CPU.txt',BASE/'preparation/CPU_isolation_host_v57_CPU.txt',BASE/'preparation/CPU_isolation_topology_proposal_v55.json',BASE/'preparation/launch_gap_scopes_v52_readout.json',BASE/'runs_launch_gap_v52/closed_audit.json',BASE/'runs_ngram_oracle_v53/closed_audit.json',BASE/'preparation/global_decode_roofline_v54.json',BASE/'preparation/native_b192_64_global768_profile100_w240_m120_v51/closed_audit.json']
paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
job.update(label='adk-e2b-qat-native-cpu12-server12-actor-b128-api6-p8192-profile100-20261017-v57',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],source_sha256={str(p):sha(p) for p in paths},decision=plan['reason']+' '+plan['intervention']+' '+plan['resource']+' '+plan['scope'])
validate(job);write(PREP/'job.json',job)
print('Prepared',PREP/'job.json','pins',len(job['source_sha256']))
