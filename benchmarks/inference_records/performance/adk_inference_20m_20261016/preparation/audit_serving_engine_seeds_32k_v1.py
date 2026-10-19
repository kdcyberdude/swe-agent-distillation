import hashlib,json,pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');campaign=json.loads((d/'ten_minute/campaign.json').read_text());items=[];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for row in campaign['rows']:
 if row['context_tokens']!=32768:continue
 for mode in ['baseline','mirage']:
  readout=pathlib.Path(row[mode]['readout']);record=json.loads(readout.read_text());run=pathlib.Path(record['run']);config=json.loads((run/'server_config.json').read_text());relative=run.relative_to(art)/pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working')
  items.append(dict(name=row['model']+'_'+mode,relative=str(relative),readout=str(readout),readout_sha256=sha(readout),server_config_sha256=sha(run/'server_config.json')))
folder=d/'native_engine_seed_logs_32k_v1';folder.mkdir(exist_ok=True)
program='''import hashlib,json,pathlib,re
rows=[]
for item in ITEMS:
 p=pathlib.Path('/source')/item['relative'];raw=p.read_bytes();log=pathlib.Path('/out')/(item['name']+'.log')
 if log.exists():assert log.read_bytes()==raw
 else:log.write_bytes(raw)
 core=[s for s in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in s];assert core
 seeds=sorted({int(re.search(r', seed=(\\d+),',s).group(1)) for s in core});rows.append(dict(**item,bytes=len(raw),log_sha256=hashlib.sha256(raw).hexdigest(),actual_engine_seeds=seeds))
pathlib.Path('/out/manifest.json').write_text(json.dumps(rows,indent=2)+'\\n');print(json.dumps(rows))
'''.replace('ITEMS',repr(items))
r=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={folder},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,capture_output=True,text=True,check=True)
rows=json.loads(r.stdout);assert len(rows)==6 and all(row['actual_engine_seeds']==[0] for row in rows)
old=pathlib.Path('/alex/gemma_swe_artifacts/benchmarks/results/training_perf/gpu_queue/jobs/gemma-e2b-full-qualification-20261015-v1/worker/generation/stock-gpu0/provenance.json');offline=json.loads(old.read_text());assert offline['config']['seed']==42
quality=root/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json';assert json.loads(quality.read_text())['engine_config']['seed']==42
out=dict(completed=True,promoted=False,post_ready_performance_window_seconds=600,actual_six_32K_native_candidate_engine_seeds=rows,native_candidate_seed_matched_within_historical_pairs=True,E2B_original_offline_engine_seed=42,Qwen_frozen_quality_engine_seed=42,scope='CPU-only exact native-log export/audit for all six historical32K timing windows. Native/candidate pairs both usedengine0; perrequest seeds do not set engine seed. These historical timingpairs remain internallyseed-matched, while APIversusoriginalofflinequality is confounded byengine0vs42 aswellas admission/runtime differences. Greedyseeds normallydo not change choices; no rootcauseclaim or qualitypromotion. Explicitseed42 E2Bcanary separatelyadmitted, no old source/result mutation. Qwen freshcompiledengines bothusedsameengine0, so seedmismatch doesnotexplain their between-engine differences.',source_sha256={str(old):sha(old),str(quality):sha(quality),str(folder/'manifest.json'):sha(folder/'manifest.json')})
(d/'preparation/serving_engine_seed_audit_32k_v1.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(completed=True,historical32Klogs=6,actual_engine_seed=0,historical_native_candidate_seeds_match=True,original_offline_quality_seed=42)))
