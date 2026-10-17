import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
sys.path.insert(0,str(perf));import inference_adk_pair_screen as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((art/'preparation/31b_pair_runtime_prepared_v1.json').read_text());prepared=pathlib.Path(spec['prepared']);runtimeproof=json.loads((d/'31b_pair_actual_serve_cpu_v1.json').read_text());assert runtimeproof['passed'] and runtimeproof['runtime_sha256']==sha(prepared/'runtime.py')
for name,digest in spec['prepared_sources_sha256'].items():assert sha(prepared/name)==digest
spec['retained_controls']={}
before=spec['native_before_reuse'];spec['retained_controls']['native_before']=dict(result=before['result'],provenance=before['provenance'],source_sha256=before['source_sha256'])
folder=q/'adk-31b-32k-native-layout-screen-20261016-v3/worker/native_after';run=pathlib.Path(json.loads((folder/'campaign_location.json').read_text())['directory'])
paths=[folder/'completion.json',folder/'provenance.json',folder/'campaign_location.json',run/'layout_screen/result.json',run/'layout_screen/requests.jsonl',run/'config.json']
assert json.loads((folder/'completion.json').read_text())['completed'];spec['retained_controls']['native_after']=dict(result=str(run/'layout_screen/result.json'),provenance=str(folder/'provenance.json'),source_sha256={str(p):sha(p) for p in paths})
spec['overrides'].update(tensor_parallel=2,pipeline_parallel=1,data_parallel=1,reserved_two_gpu_screen=True,port=20304)
spec.update(campaign_driver=str(perf/'inference_adk_pair_screen.py'),campaign_driver_sha256=sha(perf/'inference_adk_pair_screen.py'))
spec.pop('layouts');spec.pop('native_before_reuse')
spec['contract']='Retry only missing native31BoriginalQAT two5090 TP2/PP1 branch after actualruntime rejectedtwo visible GPUs beforemodelload. Isolated runtime count/names fix admits exactreservedUUID1/5pair only when explicitflagTrue and correctmodel/TP2/PP1/DP1; default6guardunchanged. Actual runtime.serve CPUcheckedthroughserver.startboundary,sevenpositive/negativecases. All0-5reserved, fouridle, exclude6. Sameoriginal32K/BF16KV/quantization/settings/18real4K-26Kactorhistories/128greedy42outputs/cachework. Bothclosednativecontrols reusedhashvalidatedandimage/policy/workchecked, nevercalledfreshbrackets; weightedPP3negative notrerun. Frozenmodel/nativecontrol/preemptiongates unchanged. Descriptivetimingonly, qualifiedgainnull; no fullfunctional/final600s/Mirage/persistentmegakernel claim. Actual frozen normalizer/Dockerargv CPUchecked. Bound600squeue22CPU195GiB/ownedDocker16CPU64GiB; retainfailedsetupandallsourcepins.'
path=perf/'research/inference_adk_31b_pair_screen_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n');references=controller.controls(spec)
sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('pair_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'])==(10,32768,24576,2,1,1)
 assert c['reserved_two_gpu_screen'] is True and c['native_vllm_python']=='/usr/bin/python3'
 assert 'CUDA_VISIBLE_DEVICES='+','.join(controller.PAIR) in command and 'VLLM_SERVER_DEV_MODE=1' in command
 assert c['vllm_extra_args']==['--enable-prompt-tokens-details','--disable-custom-all-reduce']
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=controller.PAIR))
 args.output.mkdir();directory=args.output/'CPU_ONLY';(directory/'layout_screen').mkdir(parents=True)
 (args.output/'campaign_location.json').write_text(json.dumps(dict(directory=str(directory))))
 (directory/'layout_screen/result.json').write_text(json.dumps(references['native_before']))
controller.native.run=boundary;output=pathlib.Path(tempfile.mkdtemp(prefix='31b-pair-cpu-'))/'controller';controller.run(SimpleNamespace(spec=path,output=output),spec);assert len(checks)==1
assert json.loads((output/'comparison.json').read_text())['qualified_gain'] is None
negative=json.loads(json.dumps(spec));negative['image_id']='BAD_IMAGE'
try:controller.controls(negative)
except ValueError:pass
else:raise AssertionError('Wrong-image control accepted')
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),runtime_sha256=sha(prepared/'runtime.py'),phases=checks,
 retained_controls_bytes_policy_work_validated=True,wrong_image_rejected=True,historical_failing_native_control_not_promoted=True,
 scope='Full new pair-only controller flow, exact frozen normalization and Docker argv, actual retained-control bytes/policy/18response work checks. GPU start/results explicitly stubbed to retained native records for CPU flow only. Separate actual runtime.serve positive/negative CPU proof retained. No hardware/quality/timing evidence claimed.')
(d/'31b_pair_controller_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
for p in (pathlib.Path('/tmp/prepare_31b_pair_runtime_v1.py'),pathlib.Path(__file__)):shutil.copyfile(p,d/p.name)
