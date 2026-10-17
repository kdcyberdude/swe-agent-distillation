import hashlib,importlib.util,json,os,pathlib,shutil,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf))
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
oldpath=perf/'research/inference_e2b_offline_batch85_20261016_v1.json';old=read(oldpath);prior=d/'e2b_offline_batch85_closed_audit_v1.json';closed=read(prior);assert closed['completed'] and closed['model_responses']==24 and not closed['native_correct_candidate_incorrect']
for path,digest in closed['source_sha256'].items():assert sha(pathlib.Path(path))==digest
for name,digest in old['frozen_sha256'].items():assert sha(pathlib.Path(old['frozen'])/name)==digest
bundle=art/'e2b_native_state_control_v2/inputs';bundle.mkdir(parents=True,exist_ok=True)
for name in ['inference_e2b_state_control.py','inference_e2b_native_state.py','inference_e2b_native_identity.py','inference_e2b_offline_batch_control.py','inference_bench.py']:
 source=(pathlib.Path(old['frozen']) if name in old['frozen_sha256'] else perf)/name;target=bundle/name
 if target.exists():assert sha(target)==sha(source)
 else:shutil.copyfile(source,target)
seed=art/'e2b_closed_native_compile_cache_v1';seed.mkdir(exist_ok=True);manifest=seed/'manifest.json'
if not manifest.exists():
 code="""import hashlib,json,os,pathlib,shutil
source=pathlib.Path('/closed');target=pathlib.Path('/seed');rows=[]
for key in ['VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH']:
 base=source/key
 if not base.exists():continue
 for directory,children,files in os.walk(base):
  children[:]=sorted(n for n in children if not (pathlib.Path(directory)/n).is_symlink())
  for name in sorted(files):
   path=pathlib.Path(directory)/name
   if path.is_symlink() or not path.is_file():continue
   relative=pathlib.Path('cache')/path.relative_to(source);dst=target/relative;dst.parent.mkdir(parents=True,exist_ok=True)
   if dst.exists():assert hashlib.sha256(dst.read_bytes()).digest()==hashlib.sha256(path.read_bytes()).digest()
   else:shutil.copyfile(path,dst)
   dst.chmod(0o644);rows.append(dict(relative=str(relative),bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
result=dict(image_id=IMAGE,closed_control_audit_sha256=AUDIT,files=rows,scope='Only compiler files from this independently closed original nativeMP0 GPU1 control; no live cache, IPC, FlashInferworkspace, weights or HF cache. Private copies preserve original in-container paths.')
(target/'manifest.json').write_text(json.dumps(result,indent=2)+'\\n');(target/'manifest.json').chmod(0o644)
print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows))))
""".replace('IMAGE',repr(old['image_id'])).replace('AUDIT',repr(sha(prior)))
 source=q/'adk-e2b-32k-offline-batch85-control-native030-20261016-v1/worker/generation/cache'
 subprocess.run(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','--mount',f'type=bind,source={source},target=/closed,readonly','--mount',f'type=bind,source={seed},target=/seed',old['image_id'],'-c',code],check=True,timeout=90)
cache=read(manifest);assert cache['files'] and cache['closed_control_audit_sha256']==sha(prior)
spec=dict(image_id=old['image_id'],control_spec=str(oldpath),control_spec_sha256=sha(oldpath),input=old['input'],input_sha256=old['input_sha256'],bundle=str(bundle),files_sha256={p.name:sha(p) for p in bundle.iterdir()},closed_control_audit=str(prior),closed_control_audit_sha256=sha(prior),cache_seed=str(seed),cache_manifest_sha256=sha(manifest),contract='Bounded read-only originalnativeE2B GPU1 MP0 state capture after exactoriginalB6 plus first3B1/9responses. OriginalBF16/seed42/.8/TP1PP1/maxseq6/chunk2048/32K/APCoff/compileddefaults/fastprefillOFF/greedy natural512/requestseedNone/noLP and publicprompts preserved. Onlynew official workerextension adds observation RPC aftergeneration; no native methods overridden. Loadedregisteredparameter/buffer hashes, selected publicsettings/sourcehashes and boundedCPUlogicaltokenbuffer only; not completeGPUinputhistory. No nativequality/speed/full1501/Mirage promotion. Actual9responses must independently reproduce exactclosedcontrol before interpretingstate. OnlyGPU1computes; queue reserves0-5exclusive/GPU6excluded,10CPU40GiBparent/8CPU32GiBDocker,270sDocker/300shost/360squeue. Needthischeapcontrol becauseknownAPIloss85 persists acrosscorrect actualrouting/eager/uni, while sameimageofflineMP0 retainsquality. Reuseonly validatedclosedcompilecacheprivatecopies. CPU8controllercases plus10read-onlystatecases andexactimageclassaddition checks beforeadmission. No automaticAPIvariant/fullfunctional successor.')
path=perf/'research/inference_e2b_native_state_control_20261017_v2.json'
if path.exists():assert read(path)==spec
else:path.write_text(json.dumps(spec,indent=2)+'\n')
loader=importlib.util.spec_from_file_location('state_control_actual_CPU',bundle/'inference_e2b_state_control.py');policy=importlib.util.module_from_spec(loader);loader.loader.exec_module(policy)
data=read(pathlib.Path(spec['input']));policy.original.validate_inputs(data);workspace=pathlib.Path(tempfile.mkdtemp(prefix='e2b-state-actual-CPU-',dir=art/'preparation'));commands=[];copies=[];saved=(policy.subprocess.run,shutil.copyfile,os.environ.get('CUDA_VISIBLE_DEVICES'))
class BeforeEngine(Exception):pass
def intercept(command,**kwargs):
 commands.append(command)
 if command[1]=='run':raise BeforeEngine('CPU boundary stops before Docker/model startup')
 return SimpleNamespace(returncode=0)
try:
 os.environ['CUDA_VISIBLE_DEVICES']=','.join(__import__('gpu_queue').UUIDS);policy.subprocess.run=intercept;shutil.copyfile=lambda a,b:copies.append((a,b))
 try:policy.run(SimpleNamespace(output=workspace/'out'),spec)
 except BeforeEngine:pass
 else:raise AssertionError('Must stop before model start')
finally:
 policy.subprocess.run,shutil.copyfile=saved[:2]
 if saved[2] is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 else:os.environ['CUDA_VISIBLE_DEVICES']=saved[2]
command=commands[0];assert command[command.index('--gpus')+1]=='"device=1"' and command[command.index('--cpus')+1]=='8' and command[command.index('--memory')+1]=='32g' and len(copies)==len(cache['files'])
assert f'type=bind,source={bundle},target=/reproduction/benchmarks/training_perf,readonly' in command and command[-7:]==['270s','/usr/bin/python3','/reproduction/benchmarks/training_perf/inference_e2b_state_control.py','worker','--input','/inputs.json','--output','/out/generation'][-7:]
assert all(pathlib.Path(a).is_relative_to(seed) and pathlib.Path(b).is_relative_to(workspace/'out/generation/cache') for a,b in copies)
code='import inference_e2b_state_control as p,json;d=json.load(open("/inputs.json"));p.original.validate_inputs(d);assert str(p.original.__file__).startswith("/reproduction/");print("Exact image/frozen controller import and original input contract passed; no model startup")'
subprocess.run(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/reproduction/benchmarks/training_perf','--entrypoint','/usr/bin/python3','--mount',f'type=bind,source={bundle},target=/reproduction/benchmarks/training_perf,readonly','--mount',f'type=bind,source={spec["input"]},target=/inputs.json,readonly',old['image_id'],'-c',code],check=True,timeout=40)
proof=dict(passed=True,admitted=False,model_startups=0,controller_CPU_cases=8,read_only_state_CPU_cases=10,actual_image_import_and_original_input_passed=True,actual_full_controller_Docker_boundary_passed=True,validated_private_cache_files=len(cache['files']),spec_sha256=sha(path),source_sha256={str(p):sha(p) for p in list(bundle.iterdir())+[path,manifest,pathlib.Path(__file__),perf/'test_inference_e2b_state_control.py']},scope='CPU only, no GPU/controller response evidence yet. Previous8/10regression reports plus actualfrozeninput/fullcontroller/exactimageimport/cachebinding checks. No qualification or speedclaim.')
(d/'e2b_native_state_control_CPU_v2.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);shutil.copyfile(manifest,d/'e2b_closed_native_compile_cache_manifest_v1.json');print(json.dumps({k:v for k,v in proof.items() if k!='source_sha256'}))
