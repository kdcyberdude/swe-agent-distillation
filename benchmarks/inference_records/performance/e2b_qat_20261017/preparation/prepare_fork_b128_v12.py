import hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');BASE=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP=BASE/'preparation/fork_b128_p8192_w120_m120_v12'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_fork_b128_p8192_w120_m120_v12')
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
shutil.copyfile(ROOT/'benchmarks/official_adk/fork_worker.py',ART/'fork_worker.py')
config=load(ART/'run-config.json');config.update(minutes=4,port=20530)
flags=config['vllm_extra_args'];flags[flags.index('--max-num-seqs')+1]='128';flags[flags.index('--max-num-batched-tokens')+1]='8192'
(ART/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
spec.update(prepared=str(ART),records=str(BASE/'runs_fork_b128_p8192_w120_m120_v12'),
    batch_size_per_gpu=128,measurement_seconds=120,warmup_seconds=120)
spec['prepared_sources_sha256']={name:sha(ART/name) for name in [*spec['prepared_sources_sha256'],'fork_worker.py']}
for name in spec['prepared_sources_sha256']:
    target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,target)
(PREP/'run_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
oldjob=load(BASE/'preparation/b32_p2048_w120_m600_v9/job.json')
paths=[Path(n) for n in oldjob['source_sha256'] if '/preparation/b32_' not in n]
paths += [ROOT/'benchmarks/training_perf'/n for n in ('inference_adk_qat_fork_run.py','test_inference_adk_qat_fork_run.py')]
paths += [ROOT/'benchmarks/official_adk/fork_worker.py',ROOT/'benchmarks/tests/test_adk_fork_worker.py',Path(__file__),PREP/'run_spec.json',
    BASE/'preparation/fork_delayed_deadline_failure.txt',BASE/'preparation/fork_deadline_fix_CPU.json',BASE/'preparation/preload_probe_v1.py',BASE/'preparation/preload_probe_v1.json',BASE/'preparation/fork_integration_v1.py']
paths += list((BASE/'preparation/fork_integration_v1').rglob('*'))+list((PREP/'prepared_sources').rglob('*'))
cache_manifest=PREP/'compile_cache_manifest.json';shutil.copyfile(Path(spec['compile_cache']['directory'])/'manifest.json',cache_manifest);paths.append(cache_manifest)
job=dict(label='adk-e2b-qat-fork-b128-p8192-w120-m120-20261017-v12',kind='diagnostic',gpus=list(range(6)),cpu_threads=24,worker_threads=1,max_ram_gib=180,timeout_seconds=1800,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
    source_sha256={str(p):sha(p) for p in paths if p.is_file()},
    decision='First-principles supplied-load diagnostic toward user >50% MFU with no quality loss. Closed v9 B32 actually samples only11-15 requests/step on average, with prefill in2-3% of steps; 24-core quota consumed and85.75% periods throttled. CPU-only single-thread/noTorch ADK preloader shares immutable imports and forks a separate process per original task, removing repeated SDK import cost; matched8-registry PSS1751466->259601KiB including parent. Both children pass6 actual pinned-ADK evaluator/tool/compaction cases; four host CPU regressions verify isolated globals, original IDs, absolute deadlines, expired-task no-start, CPU-delayed-child no-start and partial retention. The delayed-child case first reproduces a real late-start bug, then passes after its child-side deadline guard; process-group exit/signal races are bounded. The12 actual-SDK checks predate only this stdlib deadline amendment, which does not change SDK imports, clients or arithmetic. Use768 genuine isolated task sessions/B128 andP8192 to feed larger GEMMs; actual CPU/RAM/step/KV/preemption counters decide next step. Original checkpoint/scales/BF16KV/DP6/greedy or submission generation unchanged; no speculative decoding or arithmetic changes. Inherit adaptive24K initial/learned17K backoff and32K cap.120warm+120diagnostic, not sustained qualification or accuracy proof. Full fresh QAT serial reference precedes this queue job; candidate full quality required before promotion.24CPU pinned to queue cpuset/160GiB container/180GiB queue/exclusive0-5/no6/1800s outer bound; private native compiler seed. CPU/process regressions pass before admission.')
validate(job);(PREP/'job.json').write_text(json.dumps(job,indent=2)+'\n')
state=subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','status'],cwd=ROOT,text=True)
(PREP/'admission_status.json').write_text(state)
result=subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','enqueue',str(PREP/'job.json')],cwd=ROOT,text=True,capture_output=True)
print(result.stdout);print(result.stderr);result.check_returncode()
