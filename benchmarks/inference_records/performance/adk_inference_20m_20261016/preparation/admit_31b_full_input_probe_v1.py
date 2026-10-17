import hashlib,json,os,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';q=root/'benchmarks/results/training_perf/gpu_queue';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf));from gpu_queue import validate
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();specpath=perf/'research/inference_qat_full_input_probe_20261016_v1.json';spec=load(specpath);proofs=[d/'31b_full_input_probe_CPU_v1.json',d/'31b_full_input_controller_CPU_v1.json']
for p in proofs:assert load(p)['passed'] and load(p)['model_startups']==0 and load(p)['spec_sha256']==sha(specpath)
assert load(proofs[0])['CPU_regressions']['total_distinct']==8
sources=dict(spec['source_sha256'])
for p in [specpath,*proofs,root/'models/gemma-4-31b-it-qat-w4a16-ct/config.json']:
 sources[str(p)]=sha(p)
for p in [pathlib.Path(__file__),pathlib.Path('/tmp/prepare_31b_full_input_probe_v1.py'),pathlib.Path('/tmp/replay_31b_full_input_controller_CPU_v1.py')]:
 target=d/p.name
 if target.exists():assert sha(target)==sha(p)
 else:shutil.copyfile(p,target)
 sources[str(target)]=sha(target)
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
current=q/'jobs/adk-qwen-32k-mirage-functional-shard06-native030-20261016-v2';pid=load(current/'launch.json')['pid'];os.kill(pid,0);assert not(current/'receipt.json').exists()
job=dict(label='adk-31b-32k-full-input-projection-probe-20261016-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=1260,command=[str(root/'benchmarks/.venv/bin/python'),str(perf/'inference_qat_full_input_probe.py'),'run','--spec',str(specpath),'--output','{output}'],source_sha256=sources,decision=spec['contract']+' CPUphase-selector regression caught andfixed beforeadmission;8distinctCPUchecks andall6 actualoriginalpacked/scale matrices throughnativeColumnloader plusactual fullcontroller baseline/source/commands passed. Originalfull E2B06-example failureand31B12-example APIbatch failure independentlyaudited/retained beforethisnewboundedprobe. RunsaftercurrentQwen06release; no livepinchanges. IndependentCPUaudit andcoldoperationperformance screen beforecandidatefullmodel/quality. Thisis nativepartition research for largestmeasured distributeddecode bottleneck, noMiragecredit/promotion.')
validate(job);manifest=art/'preparation/31b_full_input_projection_probe_v1_job.json';manifest.write_text(json.dumps(job,indent=2)+'\n');shutil.copyfile(manifest,d/manifest.name);subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'enqueue',str(manifest)],cwd=root,capture_output=True,text=True,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if load(p)['label']==job['label']);ready.rename(ready.with_name('0-a28-31b-full-input-'+job['label']+'.json'))
name='adk-qwen-32k-functional-audit-shard06-20261016-v1';pending=next(p for p in (q/'ready').glob('*.json') if load(p)['label']==name);before=pending.name;pending.rename(pending.with_name('0-a27-audit06-'+name+'.json'));(d/'qwen_audit06_ready_priority_adjustment_v1.json').write_text(json.dumps(dict(confirmed_live_GPU06_pid=pid,CPU_auditor=name,old_ready_name=before,reason='AlreadyliveGPU06; onlyCPUaudit movesahead tooverlap nextnativeprojectionprobe afterleaseends. No job/spec/source/GPUlease mutation orduplicate generation.'),indent=2)+'\n')
print(json.dumps(dict(admitted=job['label'],running_at_admission=state['running'],source_files=len(sources),timeout_seconds=1260,GPU6_excluded=True,candidate_generations=0,CPUsuccessor06_can_overlap_next_probe=True)))
