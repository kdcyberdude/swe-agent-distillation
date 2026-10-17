import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sys.path.insert(0,str(perf));import inference_adk_qwen_native_snapshot_v3 as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((perf/'research/inference_adk_qwen_native_layer_snapshot_20261016_v1.json').read_text());prepared=art/'qwen32k_native_gdn_snapshot_v2';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
worker=perf/'inference_qwen_native_gdn_snapshot_worker_v2.py';proof=json.loads((d/'qwen_native_gdn_snapshot_worker_cpu_v2.json').read_text());assert proof['passed'] and proof['worker_sha256']==sha(worker)
bundle=art/'qwen32k_native_gdn_snapshot_runtime_v2';bundle.mkdir(exist_ok=True);spec['snapshot_sha256']={}
for source in (worker,perf/'inference_qwen_native_snapshot_worker_v3.py'):
 target=bundle/source.name
 if target.exists():assert sha(target)==sha(source)
 else:shutil.copyfile(source,target)
 spec['snapshot_sha256'][source.name]=sha(source)
spec.update(prepared=str(prepared),snapshot_bundle=str(bundle),phase_ports=dict(native_before=20302,native_after=20303))
flags=spec['overrides']['vllm_extra_args'];flags[flags.index('--worker-cls')+1]='inference_qwen_native_gdn_snapshot_worker_v2.NativeGDNSnapshotWorker'
spec['contract']='V2 serialization-only correction: canonical contiguous CPU byte copies handle single-element nonunit-stride metadata; native math/capture unchanged. Retain v1 report-export failure and actual first-call tensor. Actual strided tensor regression required. Bounded native-only full GDN36 diagnostic after the API-identified 256-row probe first observed a last-row difference at layer36outproj, with920equalparameters/allstaticbuffers. This is not prior-full-input equality or root-cause proof. Original installed opaque packed GDN call delegates original packed/core methods and returns exact original objects; captures full qkvz/ba and qkv/b/a, selected conv/SSM states before/after, actual metadata, core output before gated norm and packed output after. Arm only after startup, original128-tokenMTP4warmup and unarmed one-token cold control; exactlythree real-prefill calls<=2048, no graph capture, no draft/spec/decodes permitted during snapshot. Require exactwithin-engine APIoutput preservation and unique final-head rawlogit/APItoken/top5identity before secondengine. Bothfreshengines originalFP8/FP32SSM/BF16KV/xhigh/MTP4/TP1PP6/defaultcompilegraphs/APCon, original explicitUUIDPCIorder0-5/exclude6 and original32K/24576compaction. Reuse validated independent-copy compilerseed, untouched originalcache. Actual workerload/wrappers/installedGDNAttentionMetadata CPUtested before admission, plus real frozen normalizer/Dockerargv/cachemanifestcontroller flow. Captureisdiagnostic, no changedkernel/Mirage/quality/performancepromotion. Only600s final performancewindows, unchangedfullfunctionalcorpus/seeds/stoppinglimits. Bound1500squeue22CPU195GiB, Docker16CPU64GiB; preserveallpriorfailures/sources.'
path=perf/'research/inference_adk_qwen_native_gdn_snapshot_20261016_v2.json';path.write_text(json.dumps(spec,indent=2)+'\n')
sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('qwen_gdn_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'])==(10,32768,24576,1,6)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 assert f'{bundle}:/native_probe:ro' in command and 'PYTHONPATH=/native_probe' in command and not any(v.endswith(':/mirage:ro') for v in command)
 flags=c['vllm_extra_args'];assert '--enable-prefix-caching' in flags and '--enforce-eager' not in flags and '--compilation-config' not in flags
 assert flags[flags.index('--worker-cls')+1]=='inference_qwen_native_gdn_snapshot_worker_v2.NativeGDNSnapshotWorker'
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids']))
 directory=args.output/'CPU_ONLY/native_snapshot';(directory/'workers').mkdir(parents=True);(args.output/'campaign_location.json').write_text(json.dumps(dict(directory=str(directory.parent))))
 (directory/'result.json').write_text(json.dumps(dict(CPU_test_stub=True,passive_capture_output_screen_passed=True)))
 qualified={}
 for i,uuid in enumerate(spec['serving_gpu_uuids']):
  row=dict(CPU_test_stub=True,uuid=uuid,rank=i,arch=89 if i<3 else 120,parameters={'CPU_ONLY':dict(sha256='FAKE_NOT_HARDWARE')},head=dict(hidden_sha256='FAKE',logits_sha256='FAKE') if i==5 else None)
  folder=directory/'workers'/('gpu-'+uuid);folder.mkdir();(folder/'report.json').write_text(json.dumps(row));qualified[uuid]=row
 (directory/'qualified_workers.json').write_text(json.dumps(qualified))
controller.seed_cache=lambda seed,directory:None
controller.native.run=boundary;controller.probe.verify_model=lambda spec:dict(CPU_test_stub=True,scope='Original model reverified by GPU controller before actual startup')
output=pathlib.Path(tempfile.mkdtemp(prefix='native-gdn-cpu-'))/'controller';controller.run(SimpleNamespace(spec=path,output=output),spec);assert len(checks)==2
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),worker_sha256=sha(worker),phases=checks,
 scope='Whole controller through exact frozen normalizer/Docker argv; real cache manifest/image/everyfile-byte validation. Cache filesystem copy separately regression-tested; this test explicitly stubs it. Model verification/startup/worker results are synthetic CPU fixtures, not hardware/quality/timing evidence.')
(d/'qwen_native_gdn_snapshot_controller_cpu_v2.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
