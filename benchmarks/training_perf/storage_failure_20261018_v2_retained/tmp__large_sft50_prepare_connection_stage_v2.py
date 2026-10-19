import hashlib,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
os.sched_setaffinity(0,{31});root=Path('/home/kd/Desktop/proj/gemma_swe');sys.path.insert(0,str(root))
from benchmarks.training_perf import gpu_queue,large_sft_connection_stage_probe_v2 as worker,large_sft_cached_stage_memory_probe as original
from benchmarks.training_perf.large_sft_token_pipeline_diagnostics import verify_checkpoint
art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
 with p.open('x') as f:f.write(json.dumps(v,indent=2,allow_nan=False)+'\n')
failed=q/'large-sft50-stage3-connections8-profile-20261018-v1';f=read(failed/'worker/result.json')
assert read(failed/'receipt.json')['exit_code']==1 and f['complete'] and f['passed'] and len(f['encoded_allocator_memory']['samples'])==6912
assert 'invalid device ordinal' in (failed/'log.txt').read_text()
source=art/'research_sources/large_sft50_prepare_connection_stage_v2.py';source.write_bytes(Path(__file__).read_bytes())
reason=art/'stage_connections_logical_device_reporting_failure_v1.json'
write(reason,dict(utc=datetime.now(timezone.utc).isoformat(),failed_job=ref(failed/'job.json'),receipt=ref(failed/'receipt.json'),result=ref(failed/'worker/result.json'),log=ref(failed/'log.txt'),
 diagnosis='Inherited bootstrap narrows CUDA_VISIBLE_DEVICES to physicalGPU3, so torch uses logical0. V1 completed both actual stage passes, all finite/cleanup/6912allocator checks and768timing identity checks, then postrun queried nonexistent logical3. No connection profile was serialized; timings cannot be reconstructed from exited-process events.',
 correction='A sibling source-invertible main changes only the read-only resource query: current logical0, assert onevisibleGPU andphysical3, record both identities. Original sources and live32v1 preserved. Never treat original passed stage report as wholejob success.',CPU_new_tests=2,CPU_regression_total=405))
records=[]
for n in (8,32):
 old=f'large-sft50-stage3-connections{n}-profile-20261018-v1';label=old[:-2]+'v2';p=read(art/(old+'.plan.json'));j=read(art/(old+'.manifest.json'))
 for name,digest in p['source_sha256'].items():assert sha(name)==digest,name
 for path in (source,reason,Path(worker.__file__).resolve(),root/'benchmarks/training_perf/test_large_sft_connection_stage_probe_v2.py'):p['source_sha256'][str(path)]=sha(path)
 decision=p['decision']+' V1 postrun reporting failed on logical3 after bootstrap exposed onlyphysical3 aslogical0; allstagechecks completed buttimingevents were notserialized. V2 changesonly read-onlydriverquery mapping throughsourceinverse proof; reportslogical0 andphysical3 separately. RetainV1 failures/bytes; unchangedGPUmath/resources/2passgeometry/profile. CPU6checks pass including2new; maintainedaggregate405. AppendFIFO.'
 p.update(job_label=label,decision=decision,scope=decision);worker.parent.validate_settings(p);original.validate_plan(p);verify_checkpoint(p['checkpoint_identity'])
 plan=art/(label+'.plan.json');manifest=art/(label+'.manifest.json');write(plan,p)
 j.update(label=label,decision=decision,command=[str(root/'benchmarks/.venv/bin/python'),str(Path(worker.__file__).resolve()),'--plan',str(plan),'--output','{output}'],source_sha256={**p['source_sha256'],str(plan):sha(plan)})
 gpu_queue.validate(j);write(manifest,j);records.append(dict(connections=n,plan=ref(plan),manifest=ref(manifest)))
out=art/'stage3_connections_profile_preflight_v2.json';write(out,dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(source),failure=ref(reason),records=records,CPU_regression_total=405,GPU_executed=False,model_optimization_admitted=False));print(json.dumps(dict(preflight=ref(out),records=records)))
