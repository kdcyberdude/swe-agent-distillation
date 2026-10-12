"""Bounded stdlib proof of actual staged observer and unchanged owned launcher."""
import ast,hashlib,importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace as NS,ModuleType
ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)
def load(name):
    path=H/(P+name);spec=importlib.util.spec_from_file_location('private_'+name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
runtime=load('runtime-v1.py');assembly=load('assembly-v1.py');parent=load('parent-v1.py')
check('source_imports_no_framework','torch' not in sys.modules)
method=runtime.profile_method();check('actual_staged_native_inverse',len(method.body)==1)
check('actual_staged_inference_mode',ast.unparse(method.body[0].decorator_list[0])=='torch.inference_mode()')
check('original_request_registration_and_finish_callbacks',all(s in (H/(P+'runtime-v1.py')).read_text()
    for s in ('result=original_register(runner,req)','result=original_finish(runner,native_request_id)','_prior_request_capture(*args,**kwargs)')))
check('parent_no_original_cleanup_fork',"cleanup_function(lease, own, ops)(owner, out)" in parent._compiled and "signal.setitimer(signal.ITIMER_REAL, max(0.001, 230-" in parent._compiled)
check('parent_105_second_readiness_with90second_cleanup_reserve','started + 105' in parent._compiled and "req['timeout_seconds'] == 140" in parent._compiled)
class Event:
    def __init__(self,enable_timing):pass
    def record(self,stream):pass
    def query(self):return True
    def elapsed_time(self,other):return 1.0
cuda=NS(Event=Event,current_stream=lambda:None)
native=ModuleType('vllm.v1.worker.gpu.model_runner')
native.torch=NS(cuda=cuda,inference_mode=lambda:lambda fn:fn)
for n in ('SchedulerOutput','IntermediateTensors','ModelRunnerOutput'):setattr(native,n,type(n,(),{}))
sys.modules[native.__name__]=native
runner=NS(lora_manager=NS(list_adapters=lambda:[]),execute_model=lambda *a,**k:'original')
original=runner.execute_model
runtime.attach_profile(runner)
check('real_staged_method_bound_to_owned_instance',runner.execute_model.__self__ is runner and runner._grpo31_profile_original_method is original)
check('profile_installed_before_request_registration',runner._grpo31_decode_profile.requests=={})
for name in ('update_pp_decode_requests','finish_requests','free_states','add_requests','update_requests'):
    setattr(runner,name,lambda *a:None)
runner.block_tables=NS(apply_staged_writes=lambda:None)
runner.kv_connector=NS(no_forward=lambda s:'original_empty_result')
runner._merge_ec_connector_no_forward=lambda s,result:result
check('original_empty_native_step_unchanged',runner.execute_model(NS(total_num_scheduled_tokens=0))=='original_empty_result')
del sys.modules[native.__name__]
a=parent.authority()
manifest=json.loads((ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A/manifest.json').read_text())
ident='RESUMHEADPP1PROFILECPUPROOF';out=ROOT/'grpo_workstation_lab/experiments'/ident
manifest.update(id=ident,unit='grpo-lab-'+ident.lower()+'.service',command=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),str(H/(P+'worker-v1.py')),'--worker','--manifest',str(out/'manifest.json')])
manifest['resource_request'].update(artifact_root=str(out),timeout_seconds=140,host_ram_peak_gib_estimate=49,cpu_threads=2)
worker=H/(P+'worker-v1.py');manifest['source_sha256'][str(worker.relative_to(ROOT))]=hashlib.sha256(worker.read_bytes()).hexdigest()
command=a.owned_startup_command(manifest,[0,1])
check('actual_owned_command_generated_no_launch','--property=RuntimeMaxSec=140' in command and '--property=TimeoutStopSec=90' in command and '--property=KillMode=control-group' in command and '--property=MemorySwapMax=0' in command)
check('actual_actor49GiB_memory_limit',any('MemoryMax='+str(49*2**30) in s for s in command))
controller=(H/(P+'controller-v1.py')).read_text()
check('all6_original_lock_descriptors_required','isolated_queue_GPU_indices' in controller and "fcntl.flock(lab_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)" in controller)
check('no_framework_imported','torch' not in sys.modules)
names=['runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','profile-v1.py','job-prepare-v1.py','controller-v1.py']
sources={str((H/(P+n)).relative_to(ROOT)):hashlib.sha256((H/(P+n)).read_bytes()).hexdigest() for n in names}
row=dict(status='PASS',checks=checks,reviewed_new_source_sha256=sources,
    actual_model_or_GPU_run=False,authority_issued=False,original_command_example=command,
    scope='Source inverses, actual owned systemd argv and mocked instance binding only')
(H/(P+'job-proof-v1.json')).write_text(json.dumps(row,indent=2)+'\n')
print(json.dumps(dict(status='PASS',checks=len(checks),framework_imports=0,GPU_actions=0)))
