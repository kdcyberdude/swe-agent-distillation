import hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
BASE=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP=BASE/'preparation/quality_reference_v10'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_quality_reference_v10')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate
from inference_adk_qat_quality import inputs
spec=load(BASE/'preparation/b32_p2048_w120_m600_v9/run_spec.json')
old=Path(spec['prepared']);PREP.mkdir();ART.mkdir()
for name,digest in spec['prepared_sources_sha256'].items():
    source=old/name
    assert sha(source)==digest
    target=ART/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
config=load(ART/'run-config.json')
config.update(minutes=10,cpu_threads=12,memory_gib=64,port=20529)
(ART/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
reference=load(ROOT/'benchmarks/training_perf/research/inference_adk_e2b_api_functional_20261016_v2.json')
proof=load(BASE/'preparation/qat_functional_input_CPU.json')
assert proof['all_fresh_QAT_prompts_identical'] and proof['examples']==1501
prompts=PREP/'prompts.jsonl';shutil.copyfile(reference['requests'],prompts)
spec.update(prepared=str(ART),records=str(BASE/'runs_quality_reference_v10'),warmup_seconds=0,
    measurement_seconds=600,refill_tasks=False,replicated_lanes=False,
    quality=dict(mode='reference',datasets=reference['datasets'],requests=str(prompts),
                 requests_sha256=sha(prompts),docker_image=reference['docker_image']))
spec['prepared_sources_sha256']={name:sha(ART/name) for name in spec['prepared_sources_sha256']}
for name in spec['prepared_sources_sha256']:
    target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ART/name,target)
inputs(spec['quality'])
(PREP/'run_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
oldjob=load(BASE/'preparation/b32_p2048_w120_m600_v9/job.json')
paths=[Path(name) for name in oldjob['source_sha256'] if '/preparation/b32_' not in name]
paths += [ROOT/'benchmarks/training_perf'/name for name in (
    'inference_adk_qat_quality.py','test_inference_adk_qat_quality.py','inference_quality.py',
    'inference_mirage_screen.py','inference_adk_request_screen.py','inference_adk_campaign.py')]
paths += [PREP/'run_spec.json',prompts,Path(__file__),BASE/'preparation/qat_functional_input_CPU.json',BASE/'preparation/verify_quality_inputs.py']
paths += list((PREP/'prepared_sources').rglob('*'))
cache_manifest=PREP/'compile_cache_manifest.json';shutil.copyfile(Path(spec['compile_cache']['directory'])/'manifest.json',cache_manifest);paths.append(cache_manifest)
job=dict(label='adk-e2b-qat-full-serial-quality-reference-20261017-v10',kind='diagnostic',gpus=list(range(6)),
    cpu_threads=12,worker_threads=1,max_ram_gib=80,timeout_seconds=2400,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_quality.py'),
             '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
    source_sha256={str(p):sha(p) for p in paths if p.is_file()},
    decision='Fresh original E2B QAT single-request-per-replica full1501 functional reference before batching/CPU/ kernel optimizations. Original public1319math164code18retrieval inputs regenerated with actual QAT tokenizer/template: all IDs identical and fit32K; no previous BF16 outputs/grades reused. Natural greedy42 caps512/1024/128, fixed physicalGPU=index%6, original QAT/BF16KV/prefill2048/maxseq32/APC-on seed42 engine. Reference generation and CPU-only sandbox grading separate from ADK performance; no MFU/ADK accuracy promotion. Bound2400s/exclusive0-5/no6/12CPU/64GiB container/80GiBqueue. Cheap CPU controls cannot establish numerical scheduling quality; full fresh reference needed for user no-quality-loss goal.')
validate(job)
(PREP/'job.json').write_text(json.dumps(job,indent=2)+'\n')
state=subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','status'],cwd=ROOT,text=True)
(PREP/'admission_status.json').write_text(state)
result=subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python','benchmarks/training_perf/gpu_queue.py','enqueue',str(PREP/'job.json')],cwd=ROOT,text=True,capture_output=True)
print(result.stdout);print(result.stderr);result.check_returncode()
