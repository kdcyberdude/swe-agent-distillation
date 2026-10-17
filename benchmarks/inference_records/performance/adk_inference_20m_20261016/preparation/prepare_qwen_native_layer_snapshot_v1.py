import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf));import inference_adk_qwen_native_snapshot_v3 as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((perf/'research/inference_adk_qwen_native_repro_20261016_v1.json').read_text());old=pathlib.Path(spec['prepared']);prepared=art/'qwen32k_native_layer_snapshot_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 p=old/name;assert sha(p)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(p,target)
bundle=art/'qwen32k_native_layer_snapshot_runtime_v1';bundle.mkdir(exist_ok=True);source=perf/'inference_qwen_native_layer_snapshot_worker.py'
if (bundle/source.name).exists():assert sha(bundle/source.name)==sha(source)
else:shutil.copyfile(source,bundle/source.name)
workerproof=art/'preparation/qwen_native_layer_snapshot_worker_cpu_v1.json';assert json.loads(workerproof.read_text())['passed'] and json.loads(workerproof.read_text())['worker_sha256']==sha(source);shutil.copyfile(workerproof,d/workerproof.name)
spec.update(prepared=str(prepared),phase_ports=dict(native_before=20298,native_after=20299),snapshot_bundle=str(bundle),snapshot_sha256={source.name:sha(source)},
 campaign_driver=str(perf/'inference_adk_qwen_native_snapshot_v3.py'),campaign_driver_sha256=sha(perf/'inference_adk_qwen_native_snapshot_v3.py'))
spec['overrides']['vllm_extra_args']+=['--worker-cls','inference_qwen_native_layer_snapshot_worker.NativeLayerSnapshotWorker']
spec['contract']='Layer localization after verified v3 native API-identified head activation differs3.7% with920equalparameters. Native target FP8 arithmetic/output object unchanged: snapshots of last quantized input row/originalF32scales/nativeBF16output and device sequence/counters copy after original opaque function returns, including actual graph replays. Per-target named buffers also fingerprinted afterrequest; bufferdifferences alone are notcausal evidence. All bound targetFP8states must execute afterarm and matchedlast-rowcounts/order acrossengines beforefirst-local inference. API-selectedhead mustremain lastrealheadcall; otherwise no layer attribution. Fullhead APIidentity/precision/MTP4/xhigh/32K/6GPU/zeropreemption/frozen-gates unchanged. Actual Worker.load_model/native_mm CPUtested withF8/BF16 tensorsandnative returnidentity independentcopies/counters; no arithmeticcandidate/Mirage/fullquality/speed claim. V3: remove private runner input_batch metadata dependency that crashed v2 armed request before capture export; actual Worker.load_model/head wrapper CPU-tested against runner lacking that legacy field. Keep all-call snapshots and unique API-output identity gate unchanged. Reuse closed matching-image compiler cache by per-run independent copies after everyfileSHA validation, preserving seed/live caches. CPU whole-controller proof stubs filesystem cache copy only (separate independent-copy regression passed), no GPU. V2 correction: v1 captured a head call whose raw argmax/top5 did NOT match the actual API response; activation-attribution claim invalidated, equal920parameter/checkpoint/head-F64 evidence retained. Retain ALL head calls/rows during the armed single request; actual runner class retained without private scheduler fields. Require exactlyone row matches API generated token AND top5logprobs<=5e-4 before comparing engines; failfast afterfirstengine ifmissing/ambiguous. No arbitrary first/last row chosen. Original two enginesarealreadyclosed; sourcesuntouched. Bound two-fresh-engine native Qwen first-local-boundary diagnostic, after all3cache/graph modes repeat exactly withinengine yetfreshengine logprobs differ. Original FP8/MTP4/xhigh/FP32SSM/BF16KV/TP1PP6/32K/defaultcompiled/APCon unchanged. Explicit original6UUID PCIorder and all0-5exclusive/exclude6. Perengine128tokenwarmup provesactual4positionMTP, thenoriginal4K coldturnzero one-token unarmed/control and passive-armed copy. Headinput/output copied onlyafteroriginalcompute_logits returns; exactwithinengine rawscreen mustpass toqualifyinstrumentation. PostrequestRPC retains actualall6UUID/rank/arch, everytarget/draft namedparameter SHA, oneoutputstagehidden/logits tensors and7-column representedBF16FP64reference. Allrawmetricssaved; zeropreemptions required. Compareloadedparameters, thenheadinput, thenrawlogits tolocateboundary; notrootcausestatement/fullquality/speed/Mirageclaim. TwoCPUhead-identitynegative/regressiontests and actualservingimageCPUworkerhelper tests pass. Bounds1500squeue22CPU195GiB/ownedDocker16CPU64GiB; source/runtimeisolated, preserveallpriorrepro/qualityfailures.'
dependency=perf/'inference_qwen_native_snapshot_worker_v3.py';shutil.copyfile(dependency,bundle/dependency.name);spec['snapshot_sha256'][dependency.name]=sha(dependency)
spec['cache_seed']=str(art/'qwen_native_compile_cache_seed_v1');spec['cache_manifest_sha256']=sha(pathlib.Path(spec['cache_seed'])/'manifest.json')
path=perf/'research/inference_adk_qwen_native_layer_snapshot_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n')
sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('qwen_snapshot_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'])==(10,32768,24576,1,6)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 assert f'{bundle}:/native_probe:ro' in command and 'PYTHONPATH=/native_probe' in command and not any(v.endswith(':/mirage:ro') for v in command)
 flags=c['vllm_extra_args'];assert '--enable-prefix-caching' in flags and '--enforce-eager' not in flags and '--compilation-config' not in flags
 assert flags[flags.index('--worker-cls')+1]=='inference_qwen_native_layer_snapshot_worker.NativeLayerSnapshotWorker'
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids']))
 output=args.output;directory=output/'CPU_ONLY/native_snapshot';(directory/'workers').mkdir(parents=True)
 (output/'campaign_location.json').write_text(json.dumps(dict(directory=str(directory.parent))))
 (directory/'result.json').write_text(json.dumps(dict(CPU_test_stub=True,passive_capture_output_screen_passed=True)))
 qualified={}
 for i,uuid in enumerate(spec['serving_gpu_uuids']):
  folder=directory/'workers'/f'gpu-{uuid}';folder.mkdir();(folder/'report.json').write_text(json.dumps(dict(CPU_test_stub=True,uuid=uuid,rank=i,arch=89 if i<3 else 120,parameters={'CPU_ONLY':dict(sha256='FAKE_NOT_HARDWARE')},head=dict(hidden_sha256='FAKE',logits_sha256='FAKE') if i==5 else None)))
  qualified[uuid]=dict(CPU_test_stub=True,uuid=uuid,rank=i,arch=89 if i<3 else 120,parameters={'CPU_ONLY':dict(sha256='FAKE_NOT_HARDWARE')},head=dict(hidden_sha256='FAKE',logits_sha256='FAKE') if i==5 else None)
 (directory/'qualified_workers.json').write_text(json.dumps(qualified))
controller.seed_cache=lambda seed,directory: None
controller.native.run=boundary;controller.probe.verify_model=lambda spec:dict(CPU_test_stub=True,scope='Exact original checkpoint reverified in actual GPU job before startup.')
output=pathlib.Path(tempfile.mkdtemp(prefix='native-snapshot-cpu-'))/'controller';controller.run(SimpleNamespace(spec=path,output=output),spec)
assert len(checks)==2
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),worker_sha256=sha(source),phases=checks,

 scope='Layer-probe full controller flow and actual cache manifest/bytes validation, frozen normalization and Docker argv for both native phases. Cache filesystem copy explicitly stubbed; independent-copy semantics tested separately. GPU boundary/worker reports/model verification explicitly stubbed in CPU temp directory; no hardware, parameter, timing, or quality evidence claimed.')
(d/'qwen_native_layer_snapshot_controller_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))
