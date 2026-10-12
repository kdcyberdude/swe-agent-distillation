"""CPU-only actual continuation helper/source screens; synthetic archives only."""
import ast,contextlib,hashlib,inspect,json,os,subprocess,sys,tempfile,types
from pathlib import Path
worker=__import__('baseline32k-unsloth-GRPO-reference-worker-v5')
HERE=Path(__file__).resolve().parent
checks=[]
def check(name,value):
    assert value,name;checks.append(dict(check=name,passed=True))
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
class Tensor:
    def __init__(self,raw=b'abcd',dtype='torch.float32',shape=(1,)):self.raw=raw;self.dtype=dtype;self.shape=shape
    def detach(self):return self
    def cpu(self):return self
    def contiguous(self):return self
    def reshape(self,*args):return self
    def view(self,*args):return self
    def numpy(self):return self
    def tobytes(self):return self.raw
torch=types.SimpleNamespace(Tensor=Tensor,uint8='torch.uint8')
check('whole originalworker4 run inverse',worker._inverse==worker._original)
check('callbacks/loss/rewards unchanged except declared restore routes',len(worker._pairs)==9)
assert os.sched_getaffinity(0)=={43}
with tempfile.TemporaryDirectory(prefix='stock-resume-proof-') as temp:
    root=Path(temp);source=root/'input/previous-checkpoint';source.mkdir(parents=True);work=root/'output/work';work.mkdir(parents=True)
    payload=dict(global_step=33,trainer_state=dict(global_step=33,max_steps=100,stateful_callbacks={},log_history=[]),optimizer={'state':{0:{'state1':Tensor()}},'param_groups':[{'lr':1e-6,'params':[0]}]},scheduler={'last_epoch':33,'_last_lr':[1e-6]},Python_rng=(3,(1,2),None),NumPy_rng=('MT19937',Tensor(b'array','uint32',(1,)),1,0,0.),Torch_rng=Tensor(b'cpu','uint8',(3,)),CUDA_rng=[Tensor(b'gpu','uint8',(3,))])
    body={'adapter_model.safetensors':b'synthetic-only','adapter_config.json':json.dumps({'r':32,'lora_alpha':64}).encode(),'optimizer_rng.pt':b'synthetic-state-no-pickle','checkpoint.json':json.dumps(dict(label='final-partial',global_step=33,initial_full_adapter_present=True,whole_model_saved=False)).encode()}
    files=[];controls={}
    for name,raw in body.items():
        p=source/name;p.write_bytes(raw);st=p.stat();entry=dict(path='work/checkpoints/final-partial/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());files.append(entry);controls[name]=dict(bytes=len(raw),sha256=entry['sha256'],stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns])
    gate=dict(schema='baseline32k_unsloth103_runtime_gate_v1',selection_count=103,full_hash_lock_sha256=worker.prior.LOCK_SHA,installed_source_sha256={'fixture':'same'})
    receipt=dict(schema='baseline32k_unsloth_GRPO_reference_actual_v4',runtime_gate=gate,closed=True,actual_global_step=33,steps=[{'step':i} for i in range(1,34)],loss_inputs=[{}]*66,training_calls=[{'status':'returned'}]*66+[{'status':'entered'}],generation=[{'status':'returned'}]*33+[{'status':'entered'}],heldout=[{'label':'before','fixture':'retained'}],checkpoints=[dict(label='final-partial',global_step=33,initial_full_adapter_present=True,durability='files/ancestors fsynced',files=files)])
    previous=root/'input/previous-reference.json';previous.write_text(json.dumps(receipt))
    spec=dict(schema='baseline32k_unsloth_reference_resume_boundary_v1',boundary_step=33,checkpoint_label='final-partial',boundary_kind='validated_completed_optimizer_boundary_after_interrupted_generation',RNG_advanced_by_interrupted_generation=True,previous_receipt_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),files=controls)
    manifest=root/'input/resume-manifest.json'
    def write_manifest(value):manifest.write_text(json.dumps(value));return hashlib.sha256(manifest.read_bytes()).hexdigest()
    saved={};loads=[]
    def save(value,path):saved[Path(path).name]=value;Path(path).write_text('synthetic-standard-state')
    def load(path,**kwargs):loads.append((str(path),kwargs));return payload
    torch.save=save;torch.load=load;torch.cuda=types.SimpleNamespace(device_count=lambda:1)
    env={'BASELINE32K_EXPECTED_RESUME_MANIFEST_SHA256':write_manifest(spec),'BASELINE32K_EXPECTED_CPU_IDS':'0,1,2,3'}
    def mapped(value):
        text=str(value);return root/text.lstrip('/') if text.startswith('/input/') else Path(value)
    original_fn=inspect.getsource(worker.prepare_resume)
    scope=dict(Path=mapped,os=types.SimpleNamespace(environ=env,fsync=os.fsync,open=os.open,close=os.close,O_RDONLY=os.O_RDONLY,O_DIRECTORY=os.O_DIRECTORY),hashlib=hashlib,json=json,shutil=__import__('shutil'),prior=types.SimpleNamespace(prior=types.SimpleNamespace(WORK=work,output_size=lambda:sum(p.stat().st_size for p in (root/'output').rglob('*') if p.is_file() and not p.is_symlink()))))
    exec(compile(ast.parse(original_fn),'<actual-prepare-resume>','exec'),scope)
    result={'runtime_gate':gate};resume=scope['prepare_resume'](torch,result)
    check('actual standard bundle keys and singleGPU RNG mapping',set(saved)=={'optimizer.pt','scheduler.pt','rng_state.pth'} and saved['optimizer.pt'] is payload['optimizer'] and saved['rng_state.pth']['cuda'] is payload['CUDA_rng'][0])
    check('readonly adapter body symlink and untouched source', (resume['directory']/'adapter_model.safetensors').is_symlink() and all((source/k).read_bytes()==v for k,v in body.items()))
    check('actual unpickle guard uses trustedverified CPU archive explicitly',loads[0][1]==dict(map_location='cpu',weights_only=False))
    check('partial33 interruption limitation retained',result['continuation']['RNG_advanced_by_interrupted_generation'] and not result['continuation']['exact_mid_step_or_random_trajectory_resume'])
    check('previousbefore retained separately and no newbefore generation',result['continuation']['previous_before_heldout']==receipt['heldout'])
    check('standardTrainerState JSON records33/100',json.loads((resume['directory']/'trainer_state.json').read_text())['global_step']==33)
    # Negative corruption is rejected BEFORE fake state load or any new output.
    original_loads=len(loads);changed=dict(spec);changed['RNG_advanced_by_interrupted_generation']=False;env['BASELINE32K_EXPECTED_RESUME_MANIFEST_SHA256']=write_manifest(changed)
    try:scope['prepare_resume'](torch,{'runtime_gate':gate})
    except AssertionError:check('negative undeclaredinterrupted RNG rejected before state load',len(loads)==original_loads)
    else:raise AssertionError('RNG caveat')
    env['BASELINE32K_EXPECTED_RESUME_MANIFEST_SHA256']=write_manifest(spec);wrong_gate=dict(gate,full_hash_lock_sha256='wrong')
    try:scope['prepare_resume'](torch,{'runtime_gate':wrong_gate})
    except AssertionError:check('negative old librarycohort rejected before state load',len(loads)==original_loads)
    else:raise AssertionError('cohort')
    (source/'optimizer_rng.pt').write_bytes(b'corrupt')
    try:scope['prepare_resume'](torch,{'runtime_gate':gate})
    except AssertionError:check('negative archivebytes/stat mismatch rejected before state load',len(loads)==original_loads)
    else:raise AssertionError('archive')
    # Actual identity audit with dependency facades; no frameworks or tensor arithmetic.
    import builtins
    adapter={'lora_A.weight':Tensor()};optimizer=types.SimpleNamespace(state_dict=lambda:payload['optimizer']);scheduler=types.SimpleNamespace(state_dict=lambda:payload['scheduler']);state=types.SimpleNamespace(global_step=33);trainer=types.SimpleNamespace(args=types.SimpleNamespace(max_steps=100))
    def importer(name,*args,**kwargs):
        if name=='peft':return types.SimpleNamespace(get_peft_model_state_dict=lambda *a,**k:adapter)
        if name=='safetensors.torch':return types.SimpleNamespace(load_file=lambda *a,**k:dict(adapter))
        return builtins.__import__(name,*args,**kwargs)
    identity_scope=dict(fingerprint=worker.fingerprint,__builtins__=dict(vars(builtins),__import__=importer));exec(compile(ast.parse(inspect.getsource(worker.restore_identity)),'<actual-restore-identity>','exec'),identity_scope)
    result['continuation']['RNG_restore_verified']=True
    identity_scope['restore_identity'](trainer,None,optimizer,scheduler,state,torch,result,resume)
    check('actual restore identity requires33 and same optimizer/scheduler/tensors',result['continuation']['restore_identity_verified'])
    result['continuation']['restore_identity_verified']=False;bad=types.SimpleNamespace(state_dict=lambda:{'wrong':0})
    try:identity_scope['restore_identity'](trainer,None,bad,scheduler,state,torch,result,resume)
    except AssertionError:check('negative optimizer mismatch prevents update eligibility',not result['continuation']['restore_identity_verified'])
    else:raise AssertionError('optimizer mismatch')
    result['continuation']['RNG_restore_verified']=False
    try:identity_scope['restore_identity'](trainer,None,optimizer,scheduler,state,torch,result,resume)
    except AssertionError:check('negative missing actualRNG restore prevents update eligibility',not result['continuation']['restore_identity_verified'])
    else:raise AssertionError('RNG missing')
    torch.get_rng_state=lambda:payload['Torch_rng'];torch.cuda.get_rng_state=lambda:payload['CUDA_rng'][0]
    fake_np=types.SimpleNamespace(random=types.SimpleNamespace(get_state=lambda:payload['NumPy_rng']))
    def rng_import(name,*args,**kwargs):
        if name=='numpy':return fake_np
        return builtins.__import__(name,*args,**kwargs)
    rng_scope=dict(fingerprint=worker.fingerprint,hashlib=hashlib,random=types.SimpleNamespace(getstate=lambda:payload['Python_rng']),__builtins__=dict(vars(builtins),__import__=rng_import));exec(compile(ast.parse(inspect.getsource(worker.install_restore_audit)),'<actual-RNG-hook>','exec'),rng_scope)
    calls=[];trainer.args=types.SimpleNamespace(max_steps=100,gradient_accumulation_steps=2,ignore_data_skip=False,bf16=True,fp16=False,steps_per_generation=2);trainer.num_iterations=1;trainer.accelerator=types.SimpleNamespace(scaler=None);trainer._load_rng_state=lambda path:(calls.append(path) or 'original-return')
    rng_scope['install_restore_audit'](trainer,None,torch,result,resume)
    check('actual originalRNG loader delegated and archived states audited',trainer._load_rng_state('fixture')=='original-return' and calls==['fixture'] and result['continuation']['RNG_restore_verified'])
    check('actual33×2 microsteps align generationwindow2',result['continuation']['completed_microsteps']==66 and result['continuation']['original_generation_window_microsteps']==2)
    trainer.args.steps_per_generation=4
    try:rng_scope['install_restore_audit'](trainer,None,torch,result,resume)
    except AssertionError:check('negative missingGRPO bufferedwindow alignment rejected',True)
    else:raise AssertionError('buffer alignment')
    cpu_scope=dict(os=types.SimpleNamespace(environ={'BASELINE32K_EXPECTED_CPU_IDS':'4,5,6,7'}));exec(compile(ast.parse(inspect.getsource(worker.expected_cpus)),'<actualCPUcontract>','exec'),cpu_scope)
    check('actual dynamic4CPU contract accepts disjoint root IDs',cpu_scope['expected_cpus']()=={4,5,6,7})
    for ids in ['0,0,1,2','0,1,2,26','0,1,2']:
        cpu_scope['os'].environ['BASELINE32K_EXPECTED_CPU_IDS']=ids
        try:cpu_scope['expected_cpus']()
        except AssertionError:check('negative CPUcontract '+ids,True)
        else:raise AssertionError(ids)
source_dir=HERE.parents[2]/'benchmarks/results/training_perf/unsloth103-trainer-resume-source-v1'
hf=(source_dir/'transformers/trainer.py').read_text();grpo=(source_dir/'UnslothGRPOTrainer.py').read_text()
check('actualHF PEFT trainable resume and optimizer/scheduler hooks',all(x in hf for x in ['model.load_adapter(resume_from_checkpoint, active_adapter, is_trainable=True)','self._load_optimizer_and_scheduler(resume_from_checkpoint)','self.state = TrainerState.load_from_json','self._load_rng_state(resume_from_checkpoint)']))
check('actualHF RNG weights-only safe-global route accepts standardfields',all(x in hf for x in ['with safe_globals():','checkpoint_rng_state = torch.load(rng_file, weights_only=True)','checkpoint_rng_state["python"]','checkpoint_rng_state["numpy"]','checkpoint_rng_state["cpu"]']))
check('actualGRPO regenerates unstored buffer and explicitly supportsresumeNone',all(x in grpo for x in ['self._step = 0','self._buffered_inputs = None','if self._step % generate_every == 0 or self._buffered_inputs is None:','inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]']))
check('firstnewstep34 and only67 continuation callbacks represented',"list(range(resume['step']+1,MAX_STEPS+1))" in worker._changed and len(range(34,101))==67)
check('original firstpositiveLR/genuine andterminal audits retained',worker._inverse==worker._original and 'restore_identity' in worker._changed)
r=subprocess.run([sys.executable,'-B',worker.__file__],capture_output=True,text=True,timeout=10)
check('actual default-off worker noGPU/framework calls',r.returncode==0 and json.loads(r.stdout)['frameworks_GPU_Docker_calls']==0 and not r.stderr)
report=dict(schema='baseline32k_unsloth_reference_continuation_CPUproof_v5',passed=True,worker=pin(Path(worker.__file__)),checks=checks,source_provenance=[pin(source_dir/n) for n in ['transformers/trainer.py','transformers/trainer_callback.py','transformers/trainer_utils.py','UnslothGRPOTrainer.py']],standard_resume_scope='Actual helper bodies on temporary synthetic archives/dependency facades plus actual installed source-route checks; no model/tensor payload, frameworks, GPU or actual Trainer/serializer runtime qualification.',held=['Actual trusted33 archive deserialization and standardPEFT load','Actual adapter/optimizer/scheduler identity and archived advancedRNG restored','Actual firstnewstep34/firstpositiveLR genuine update','Actual generatedGRPO buffer/window and dataloader skip runtime','Final100 quality and concurrency performance separately scoped'],resources=dict(CPU=43,RAM_limit_MiB=2048,GPU_Docker_framework_calls=0,model_tensor_payload_reads=0,network_bytes=0))
output=HERE/'baseline32k-unsloth-GRPO-reference-CPUproof-v5.json';output.open('x').write(json.dumps(report,indent=2)+'\n');print(json.dumps({'proof':pin(output),'worker':report['worker'],'checks':len(checks)}))
