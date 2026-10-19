import hashlib,json,os,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf));import inference_qat_full_input_probe as probe
specpath=perf/'research/inference_qat_full_input_probe_20261016_v1.json';spec=json.loads(specpath.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();checks=[];temporary=pathlib.Path(tempfile.mkdtemp(prefix='CPU_NO_ENGINE-fullk-',dir=art/'preparation'));os.environ['CUDA_VISIBLE_DEVICES']=','.join(spec['gpu_uuids'])
def boundary(command,env,**kwargs):
 phase=command[command.index('--phase')+1];output=pathlib.Path(command[command.index('--output')+1]);output.mkdir();assert command[0]==sys.executable and pathlib.Path(command[1])==perf/'inference_qat_full_input_probe.py' and kwargs['timeout']==400 and kwargs['check'] and env['VLLM_ENABLE_V1_MULTIPROCESSING']=='0'
 if phase=='capture':
  (output/'common').mkdir()
  for key in probe.KEYS:(output/'common'/f'layer{key}.pt').write_bytes(b'CPU_SYNTHETIC_CONTROLLER_POSTCONDITION_ONLY')
 (output/'full_input_probe.json').write_text(json.dumps(dict(completed=True,phase=phase,CPU_stub=True)))
 checks.append(dict(phase=phase,source_and_original_baseline_guards_not_mocked=True,timeout_seconds=400,OMP_threads=env['OMP_NUM_THREADS'],CUDA_workers_started=0))
probe.subprocess.run=boundary;probe.run(SimpleNamespace(spec=specpath,output=temporary/'run'),spec);assert [c['phase'] for c in checks]==['capture','native_tp2','full_input']
out=dict(passed=True,model_startups=0,spec_sha256=sha(specpath),source_sha256=spec['source_sha256'],checks=checks,scope='Actual controller source guards, original complete63sample baseline evidence, canonicalGPUmask and bounded sequential subprocess commands exercised. ONLY GPU child boundary intercepted using explicit synthetic PT existence/phase receipt stubs. These files are not tensors/model outcomes and never reused by any GPU run. No GPU numerical/performance/quality evidence.',CPU_only_artifact_root=str(temporary));(d/'31b_full_input_controller_CPU_v1.json').write_text(json.dumps(out,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(dict(passed=True,checks=checks,model_startups=0)))
