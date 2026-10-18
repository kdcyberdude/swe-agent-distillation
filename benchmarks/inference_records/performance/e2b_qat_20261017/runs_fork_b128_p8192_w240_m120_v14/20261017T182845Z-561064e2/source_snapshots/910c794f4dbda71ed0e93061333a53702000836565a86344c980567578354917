import hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');BASE=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP=BASE/'preparation/fork_b128_p8192_w240_m120_v14'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_fork_b128_p8192_w240_m120_v14')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda p:json.loads(p.read_text())
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
spec=load(BASE/'preparation/b32_p2048_w120_m600_v9/run_spec.json');old=Path(spec['prepared'])
assert shutil.disk_usage(ART.parent).free>64*2**30
proof=load(BASE/'preparation/preload_probe_v1.json');assert proof['parent_client_unchanged'] and proof['parent_threads']==1 and not proof['torch_imported']
PREP.mkdir();ART.mkdir()
for name,digest in spec['prepared_sources_sha256'].items():
    source=old/name;assert sha(source)==digest
    target=ART/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)

for name in ('fork_worker.py','readonly_inputs.py'):
    shutil.copyfile(ROOT/'benchmarks/official_adk'/name,ART/name)
shutil.copyfile(BASE/'preparation/compaction_attempt_threshold_v14/source/context_monitor.py',ART/'context_monitor.py')
config=load(ART/'run-config.json');config.update(minutes=6,port=20532)
flags=config['vllm_extra_args'];flags[flags.index('--max-num-seqs')+1]='128';flags[flags.index('--max-num-batched-tokens')+1]='8192'
(ART/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
spec.update(prepared=str(ART),records=str(BASE/'runs_fork_b128_p8192_w240_m120_v14'),
    batch_size_per_gpu=128,measurement_seconds=120,warmup_seconds=240)
spec['prepared_sources_sha256']={name:sha(ART/name) for name in [*spec['prepared_sources_sha256'],'fork_worker.py','readonly_inputs.py']}
for name in spec['prepared_sources_sha256']:
    target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,target)
(PREP/'run_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
oldjob=load(BASE/'preparation/b32_p2048_w120_m600_v9/job.json')
paths=[Path(n) for n in oldjob['source_sha256'] if '/preparation/b32_' not in n]
paths += [ROOT/'benchmarks/training_perf'/n for n in ('inference_adk_qat_fork_run.py','test_inference_adk_qat_fork_run.py')]
paths += [ROOT/'benchmarks/official_adk/fork_worker.py',ROOT/'benchmarks/tests/test_adk_fork_worker.py',ROOT/'benchmarks/official_adk/readonly_inputs.py',ROOT/'benchmarks/tests/test_adk_readonly_inputs.py',ROOT/'benchmarks/official_adk/deduplicate_inputs.py',ROOT/'benchmarks/tests/test_adk_deduplicate_inputs.py',Path(__file__),PREP/'run_spec.json',
    BASE/'preparation/fork_delayed_deadline_failure.txt',BASE/'preparation/fork_deadline_fix_CPU.json',BASE/'preparation/readonly_inputs_actual_SDK_CPU_v2.txt',BASE/'preparation/readonly_inputs_native_restore_CPU_v3.txt',BASE/'preparation/quality_reference_v10/closed_audit.json',ROOT/'benchmarks/tests/test_adk_context_attempt_threshold.py',BASE/'preparation/compaction_attempt_threshold_v14/source/context_monitor.py',BASE/'preparation/compaction_attempt_threshold_v14/CPU_results.txt',BASE/'preparation/compaction_attempt_threshold_v14/SDK_regressions.txt',BASE/'preparation/compaction_attempt_threshold_failure_v1.txt',BASE/'preparation/preload_probe_v1.py',BASE/'preparation/preload_probe_v1.json',BASE/'preparation/fork_integration_v1.py']
paths += list((BASE/'preparation/fork_integration_v1').rglob('*'))+list((PREP/'prepared_sources').rglob('*'))
cache_manifest=PREP/'compile_cache_manifest.json';shutil.copyfile(Path(spec['compile_cache']['directory'])/'manifest.json',cache_manifest);paths.append(cache_manifest)
job=dict(label='adk-e2b-qat-fork-b128-p8192-w240-m120-20261017-v14',kind='diagnostic',gpus=list(range(6)),cpu_threads=24,worker_threads=1,max_ram_gib=180,timeout_seconds=1800,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
    source_sha256={str(p):sha(p) for p in paths if p.is_file()},
    decision='V12 resource failure is retained: 768 task setups copied roughly198GB of scratch, fillingAlex; five-minute-old per-client SDK import sharing alone did not address snapshot/wheel copies. Owned run stopped, no performance/quality promotion.112142 byte-identical immutable input copies now share inodes, recovering97601400832 allocated bytes; paths/content hashes/metadata journals and all unique failures remain. New per-sandbox aliases reference only original snapshots.tgz/wheels.whl on their read-only input mount, while every editable workspace remains private.21 actual-SDK checks pass; a further native extract_snapshot test verifies read-only aliases, original archive reads/removal, two private editable workspaces, mutable input copies, retained output and original path-traversal rejection.18 host process/deadline/resource regressions pass. 64GiB disk admission floor; 2second monitor signals only the owned CPU-parent PID at16GiB free, stopping all task lanes as a resource failure without claiming user cancellation. V12 cpuset fixed CFS stalls: 2/2213 throttled periods and725microseconds versus85.75% before; anonymous memory43.4GiB, most remaining cgroup usage was duplicated input page cache. Next fixedB128/P8192, 240warm+120diagnostic for768 real ADK sessions, no arithmetic/gen-policy/KV changes or Torch profiler. Original QAT32K/TP1PP1DP6 and adaptive24K initial/learned threshold remain. The pendingV13 was withdrawn withoutGPUexecution; this successor retains its queue position. A peer backoff no longer relabels another episode already configured at the old threshold: three actual-SDK regressions reproduce actor/provider double-backoff and wrong summary-threshold reporting, then all30 monitor/official-runtime regressions pass for the candidate. The prepared monitor changes only this provenance/backoff handling and actor-vs-summary error wording; stable learned state is reused and production sources remain intact. Full fresh QAT serial reference closes1501cases,1221correct; eventual best candidate must preserve all1221 before sustained50% qualification.24CPU/160GiB container/180GiB queue/exclusive0-5/no6/1800s outer bound. No duplicate quality reference or batch sweep.')
validate(job);(PREP/'job.json').write_text(json.dumps(job,indent=2)+'\n')
state=subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','status'],cwd=ROOT,text=True)
(PREP/'admission_status.json').write_text(state)
result=subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','enqueue',str(PREP/'job.json')],cwd=ROOT,text=True,capture_output=True)
print(result.stdout);print(result.stderr);result.check_returncode()
