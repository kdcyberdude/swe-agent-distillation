import hashlib,json,pathlib,subprocess,importlib.util
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';out=d/'native_server_logs_32k_closed_v2';out.mkdir(exist_ok=False)
items=[]
q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
for label,prefix,phases in [('adk-qwen-32k-production-matched-native030-20261016-v1','qwen',('native_before','mirage','native_after')),('adk-31b-32k-native-layout-screen-20261016-v3','31b',('weighted_pp3','native_after')),('adk-e2b-32k-uncached-concurrency-native030-20261016-v1','e2b_uncached',('',))]:
    assert (q/label/'receipt.json').exists()
    for phase in phases:
        run=pathlib.Path(json.loads((q/label/'worker'/phase/'campaign_location.json').read_text())['directory']);config=json.loads((run/'server_config.json').read_text())
        relative=run.relative_to(art)/pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working')
        assert relative.parts[-2]=='tmp' and relative.name.startswith('inference_server_')
        items.append(dict(name=prefix+'_'+phase,relative=str(relative)))
program='''import hashlib,json,pathlib
rows=[]
for item in ITEMS:
 p=pathlib.Path('/source')/item['relative'];raw=p.read_bytes();target=pathlib.Path('/out')/(item['name']+'.log');target.write_bytes(raw);text=raw.decode(errors='replace')
 rows.append(dict(**item,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),prefix_on='enable_prefix_caching=True' in text,prefix_off='enable_prefix_caching=False' in text,kv_auto='kv_cache_dtype=auto' in text,graph_capture_completed_lines=[line for line in text.splitlines() if 'Graph capturing finished' in line or 'Capturing CUDA graphs' in line]))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,scope='Exact named native server logs from six CLOSED phases; CPU read-only source mount. No GPU/cache/source change.'),indent=2)+'\\n')
print(json.dumps([dict(name=r['name'],bytes=r['bytes'],prefix_on=r['prefix_on'],prefix_off=r['prefix_off'],graph_capture_evidence=bool(r['graph_capture_completed_lines'])) for r in rows]))
'''.replace('ITEMS',repr(items))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={out},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
module=importlib.util.spec_from_file_location('retain','/tmp/retain_inference_evidence.py');r=importlib.util.module_from_spec(module);module.loader.exec_module(r)
source=art/'31b32k_native_layout_screen_v2/runs/20261016T174642Z-09b477b0';assert 'Expected exactly the six selected GPUs' in (source/'server.log').read_text()
r.retain(source,d/'31b_native_layout_v3/5090_tp2_failed')
