import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
sys.path.insert(0,str(perf));import inference_adk_qwen_native_repro as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((perf/'research/inference_adk_qwen_production_matched_20261016_v1.json').read_text())
old=pathlib.Path(spec['prepared']);prepared=art/'qwen32k_native_repro_v1';prepared.mkdir(exist_ok=False)
for name,digest in spec['prepared_sources_sha256'].items():
    p=old/name;assert sha(p)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
spec['prepared']=str(prepared);flags=spec['overrides']['vllm_extra_args'];i=flags.index('--worker-cls');del flags[i:i+2]
for key in ('mirage','prerequisite','prerequisite_sha256'):spec.pop(key)
spec['phase_ports']=dict(production=20288,uncached=20289,compiled_no_graphs=20290)
spec['serving_gpu_uuids']=[controller.native.UUIDS[i] for i in (2,3,4,0,1,5)]
spec['campaign_driver']=str(perf/'inference_adk_qwen_native_repro.py');spec['campaign_driver_sha256']=sha(pathlib.Path(spec['campaign_driver']))
spec['contract']='Native-only originalFP8/MTP4/xhigh/FP32SSM/BF16KV 32K prefill reproducibility diagnostic. Three one-factor modes: original compiled/APC-on, compiled/APC-off, mode3 compiled/APC-on with CUDAgraphsNONE. Exactly same original PCI GPUorder by explicit sixUUIDs. Each mode retains128-token warmup with actual4positionMTPcounters plus6cold original turnzero4K-26K histories x3one-token repeats. Cacheclear beforeeveryprobe, zerocachedtokens, zeropreemptions, exactIDs/top5/logprob5e-4 withinengine. Originalproductionfreshnative controls differ, so no furtherexpensivefullquality admitted untilunderstood; thisisolates first-token variation beforeautoregressivecontinuations. Onefreshenginepermode doesnot isolatecross-modecause. No Mirage/speed/10minuteperformance/fullquality claim. Queueall0-5/exclude6 bound1800s22CPU195GiB, ownedDocker16CPU64GiB. Frozenexistingpreparedsourcescopiedunchanged; preserveallpriorfailures.'
path=perf/'research/inference_adk_qwen_native_repro_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n')
base=json.loads((prepared/'run-config.json').read_text());sys.path.insert(0,str(prepared));checks=[]
def verify_model(settings):return dict(CPU_test_stub=True,scope='Model bytes are reverified by actual GPU job before startup; CPU normalizer test deliberately skips large checkpoint hashing.')
controller.verify_model=verify_model
def boundary(args,settings,configure):
    module=importlib.util.spec_from_file_location('native_repro_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
    config=benchmark.normalize(base|settings['overrides'],prepared)
    command=benchmark.docker_command(config,prepared,pathlib.Path('/CPU_NO_MODEL_START'),'CPU_NO_MODEL_START')
    assert command[command.index('--entrypoint')+1]=='python3'
    assert command[command.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert not any('mirage' in v.lower() for v in command if 'qwen32k_native_repro' not in v and '/model:ro' not in v)
    assert (config['minutes'],config['context_length'],config['compaction_tokens'],config['tensor_parallel'],config['pipeline_parallel'])==(10,32768,24576,1,6)
    assert config['native_vllm_python']=='/usr/bin/python3'
    flags=config['vllm_extra_args'];assert json.loads(flags[flags.index('--speculative-config')+1])==dict(method='mtp',num_speculative_tokens=4)
    mode=next(k for k,v in spec['phase_ports'].items() if v==config['port'])
    checks.append(dict(mode=mode,port=config['port'],actual_normalizer=True,actual_docker_argv=True,CUDA_VISIBLE_DEVICES=spec['serving_gpu_uuids']))
    output=args.output;output.mkdir();directory=output/'CPU_ONLY';(directory/'native_repro').mkdir(parents=True)
    (output/'campaign_location.json').write_text(json.dumps(dict(directory=str(directory))))
    (directory/'native_repro/result.json').write_text(json.dumps(dict(CPU_test_stub=True)))
controller.native.run=boundary
out=pathlib.Path(tempfile.mkdtemp(prefix='qwen-native-repro-cpu-'))/'controller';controller.run(SimpleNamespace(spec=path,output=out),spec)
assert [r['mode'] for r in checks]==list(controller.MODES)
proof=dict(passed=True,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),model_startups=0,phases=checks,
    scope='Full CPU controller flow through actual frozen normalizer/Docker argv. Model verification and engine boundary explicitly stubbed; no GPU/timing evidence generated. Actual native vLLM config validation recorded separately.')
dest=art/'preparation/qwen_native_repro_controller_cpu_v1.json';dest.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))
