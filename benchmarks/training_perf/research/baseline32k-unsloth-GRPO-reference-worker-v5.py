"""Default-off completed-boundary continuation of the separate103 stock reference."""
import argparse,ast,hashlib,json,os,random,shutil
from pathlib import Path
prior=__import__('baseline32k-unsloth-GRPO-reference-worker-v4')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='9efefab6411db63d63b725d33e605e901718619c352b6fcdfbc0316582eeb81b'

def expected_cpus():
    values=os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')
    cpus={int(x) for x in values}
    assert len(values)==len(cpus)==4 and all(0<=x<=25 for x in cpus)
    return cpus

def fingerprint(value,torch):
    """Represented tensor identity, ignoring only device location."""
    if isinstance(value,torch.Tensor):
        raw=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return dict(shape=list(value.shape),dtype=str(value.dtype),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    if isinstance(value,dict):return [[type(k).__name__+':'+repr(k),fingerprint(v,torch)] for k,v in sorted(value.items(),key=lambda x:(type(x[0]).__name__,repr(x[0])))]
    if isinstance(value,(tuple,list)):return dict(type=type(value).__name__,items=[fingerprint(x,torch) for x in value])
    assert value is None or isinstance(value,(str,int,float,bool)),type(value)
    return dict(type=type(value).__name__,value=value)

def prepare_resume(torch,result):
    """Trusted readonly archive → NEW ordinary HF resume files; no input writes."""
    manifest_path=Path('/input/resume-manifest.json');raw=manifest_path.read_bytes()
    expected=os.environ['BASELINE32K_EXPECTED_RESUME_MANIFEST_SHA256']
    assert len(expected)==64 and hashlib.sha256(raw).hexdigest()==expected
    spec=json.loads(raw);assert spec['schema']=='baseline32k_unsloth_reference_resume_boundary_v1'
    step=spec['boundary_step'];assert isinstance(step,int) and 0<step<100
    previous=Path('/input/previous-reference.json');previous_raw=previous.read_bytes()
    assert len(previous_raw)<=32*2**20 and hashlib.sha256(previous_raw).hexdigest()==spec['previous_receipt_sha256']
    receipt=json.loads(previous_raw)
    assert receipt['schema']=='baseline32k_unsloth_GRPO_reference_actual_v4'
    for key in ('schema','selection_count','full_hash_lock_sha256','installed_source_sha256'):
        assert receipt['runtime_gate'][key]==result['runtime_gate'][key], 'Previous library/source cohort mismatch '+key
    label=spec['checkpoint_label'];assert label=='step-'+str(step) or label=='final-partial'
    row=next(x for x in receipt['checkpoints'] if x['label']==label)
    assert row['global_step']==step and row['initial_full_adapter_present'] and 'fsynced' in row['durability']
    if label=='final-partial':
        assert spec['boundary_kind']=='validated_completed_optimizer_boundary_after_interrupted_generation'
        assert spec['RNG_advanced_by_interrupted_generation'] is True
        assert receipt['closed'] and receipt['actual_global_step']==len(receipt['steps'])==step
        assert [x['step'] for x in receipt['steps']]==list(range(1,step+1))
        assert len(receipt['loss_inputs'])==2*step
        returned=[x for x in receipt['training_calls'] if x['status']=='returned']
        entered=[x for x in receipt['training_calls'] if x['status']=='entered']
        assert len(returned)==2*step and len(entered)<=1
        assert not entered or receipt['training_calls'][-1] is entered[0]
        assert receipt['generation'][-1]['status']=='entered' and not receipt.get('partial_checkpoint_error')
    source=Path('/input/previous-checkpoint');by_name={Path(x['path']).name:x for x in row['files']}
    assert set(by_name)=={'adapter_model.safetensors','adapter_config.json','optimizer_rng.pt','checkpoint.json'}
    assert set(spec['files'])==set(by_name)
    for name,item in by_name.items():
        path=source/name;stat=path.stat();control=spec['files'][name]
        assert path.is_file() and not path.is_symlink() and stat.st_size==item['bytes']==control['bytes']
        assert item['sha256']==control['sha256'] and stat.st_size<=384*2**20
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==control['stat']
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*2**20),b''):digest.update(block)
        assert digest.hexdigest()==control['sha256']
    meta=json.loads((source/'checkpoint.json').read_text())
    assert meta['label']==label and meta['global_step']==step and meta['initial_full_adapter_present'] and meta['whole_model_saved'] is False
    adapter_config=json.loads((source/'adapter_config.json').read_text())
    assert adapter_config['r']==32 and adapter_config['lora_alpha']==64
    payload=torch.load(source/'optimizer_rng.pt',map_location='cpu',weights_only=False)
    assert payload['global_step']==payload['trainer_state']['global_step']==step
    assert payload['optimizer'] is not None and payload['scheduler'] is not None
    assert payload['trainer_state']['max_steps']==100 and len(payload['CUDA_rng'])==torch.cuda.device_count()==1
    directory=prior.prior.WORK/'resume'/('checkpoint-'+str(step));directory.mkdir(parents=True,exist_ok=False)
    (directory/'adapter_model.safetensors').symlink_to(source/'adapter_model.safetensors')
    shutil.copyfile(source/'adapter_config.json',directory/'adapter_config.json')
    torch.save(payload['optimizer'],directory/'optimizer.pt')
    torch.save(payload['scheduler'],directory/'scheduler.pt')
    (directory/'trainer_state.json').write_text(json.dumps(payload['trainer_state'],indent=2)+'\n')
    rng=dict(python=payload['Python_rng'],numpy=payload['NumPy_rng'],cpu=payload['Torch_rng'],cuda=payload['CUDA_rng'][0])
    torch.save(rng,directory/'rng_state.pth')
    assert prior.prior.output_size()<=2*2**30
    for path in directory.iterdir():
        if not path.is_symlink():
            assert path.stat().st_size<=384*2**20
            with path.open('rb') as handle:os.fsync(handle.fileno())
    for path in (directory,directory.parent,directory.parent.parent):
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    result['continuation']=dict(manifest_SHA256=expected,origin_receipt_SHA256=spec['previous_receipt_sha256'],boundary_step=step,checkpoint_label=label,boundary_kind=spec['boundary_kind'],RNG_advanced_by_interrupted_generation=spec.get('RNG_advanced_by_interrupted_generation',False),new_callback_count=0,restore_identity_verified=False,RNG_restore_verified=False,previous_segment=dict(actual_global_step=receipt.get('actual_global_step'),checkpoint_step=step,retained_other_steps_not_replayed=True),previous_before_heldout=[x for x in receipt['heldout'] if x['label']=='before'],bundle=str(directory),checkpoint_body_symlink_readonly=True,exact_mid_step_or_random_trajectory_resume=False,raw_configured100_rates_valid=False,GRPO_buffer_resume='Original standard generated trainer starts _step=0/_buffered_inputs=None and regenerates; buffer/in-flight generation are not archived. Exact RNG payload restoration does not rewind interrupted generation or guarantee the original random trajectory.')
    assert len(result['continuation']['previous_before_heldout'])==1
    return dict(step=step,directory=directory,payload=payload,rng=rng,source=source)

def install_restore_audit(trainer,model,torch,result,resume):
    assert trainer.args.gradient_accumulation_steps==2 and trainer.args.ignore_data_skip is False
    assert trainer.args.bf16 and not trainer.args.fp16 and getattr(trainer.accelerator,'scaler',None) is None, 'Unarchived FP16 scaler state is unsupported'
    period=trainer.args.steps_per_generation*trainer.num_iterations
    assert period>0 and resume['step']*2%period==0, 'Checkpoint is not at original GRPO generation-window boundary'
    result['continuation'].update(original_generation_window_microsteps=int(period),completed_microsteps=resume['step']*2,standard_GRPO_window_alignment_verified=True)
    original=trainer._load_rng_state
    def restored_rng(path):
        value=original(path)
        import numpy as np
        actual=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
        # NumPy state includes a CPU ndarray; normalize its exact bytes without a cast.
        def normalized(r):
            r=dict(r);state=r['numpy'];r['numpy']=[state[0],dict(dtype=str(state[1].dtype),shape=list(state[1].shape),sha256=hashlib.sha256(state[1].tobytes()).hexdigest()),*state[2:]]
            return r
        assert fingerprint(normalized(actual),torch)==fingerprint(normalized(resume['rng']),torch)
        result['continuation']['RNG_restore_verified']=True
        return value
    trainer._load_rng_state=restored_rng

def restore_identity(trainer,model,optimizer,scheduler,state,torch,result,resume):
    if result['continuation']['restore_identity_verified']:return
    assert state.global_step==resume['step'] and trainer.args.max_steps==100
    assert result['continuation']['RNG_restore_verified']
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    expected=load_file(str(resume['source']/'adapter_model.safetensors'),device='cpu')
    actual=get_peft_model_state_dict(model,save_embedding_layers=False)
    assert fingerprint(actual,torch)==fingerprint(expected,torch), 'Restored adapter identity mismatch'
    assert fingerprint(optimizer.state_dict(),torch)==fingerprint(resume['payload']['optimizer'],torch), 'Restored optimizer identity mismatch'
    assert fingerprint(scheduler.state_dict(),torch)==fingerprint(resume['payload']['scheduler'],torch), 'Restored scheduler identity mismatch'
    result['continuation'].update(restore_identity_verified=True,restored_global_step=int(state.global_step),restored_optimizer_class=optimizer.__class__.__module__+'.'+optimizer.__class__.__qualname__,identity_scope='Exact represented adapter/optimizer/scheduler tensors and scalar state before first new optimizer mutation; device ignored only.')

_original=prior._changed
_pairs=[
 ('BASELINE32K_UNSLOTH_GRPO_REFERENCE103_ROOT_ALLOWED','BASELINE32K_UNSLOTH_GRPO_REFERENCE103_RESUME_ROOT_ALLOWED'),
 ('os.sched_getaffinity(0)=={0,1,2,3}','os.sched_getaffinity(0)==expected_cpus()'),
 ("schema='baseline32k_unsloth_GRPO_reference_actual_v4'","schema='baseline32k_unsloth_GRPO_reference_continuation_actual_v5'"),
 ("            def on_pre_optimizer_step(self,args,state,control,**kwargs):\n                self.LR=", "            def on_pre_optimizer_step(self,args,state,control,**kwargs):\n                restore_identity(trainer,model,kwargs['optimizer'],kwargs['lr_scheduler'],state,torch,result,resume)\n                self.LR="),
 ("        heldout(scope,model,tokenizer,torch,result,'before');publish();deadline()\n        checkpoint(model,None,trainer.state,torch,np,'initial',result);publish()", "        resume=prepare_resume(torch,result)\n        install_restore_audit(trainer,model,torch,result,resume)\n        result['heldout']=list(result['continuation']['previous_before_heldout']);publish();deadline()"),
 ('try:train_result=trainer.train()','try:train_result=trainer.train(resume_from_checkpoint=str(resume[\'directory\']))'),
 ('trainer.state.global_step==MAX_STEPS and len(result[\'steps\'])==MAX_STEPS',"trainer.state.global_step==MAX_STEPS and [x['step'] for x in result['steps']]==list(range(resume['step']+1,MAX_STEPS+1))"),
 ("        checkpoint(model,trainer.optimizer,trainer.state,torch,np,'final',result,trainer.lr_scheduler);publish()", "        result['continuation'].update(new_callback_count=len(result['steps']),actual_new_updates_per_training_wall_second=len(result['steps'])/result['training_wall_seconds'],actual_new_training_wall_seconds=result['training_wall_seconds'])\n        checkpoint(model,trainer.optimizer,trainer.state,torch,np,'final',result,trainer.lr_scheduler);publish()"),
 ('Actual original100-step/default4096 matrix GRPO in explicitly separate103/TF5.8 cohort, with declared localRO/compat/audit/eval and every20-step durable checkpoint controls.', 'Completed-boundary continuation to total100/default4096 in same103/TF5.8 objective, with standardHF model/optimizer/scheduler/trainer/RNG resume and separate observed segment; concurrent hardware cohort and random trajectory remain separately scoped.')]
_changed=_original
for before,after in _pairs:
    assert _changed.count(before)==1,before
    _changed=_changed.replace(before,after)
_inverse=_changed
for before,after in reversed(_pairs):_inverse=_inverse.replace(after,before)
assert _inverse==_original
_scope=dict(prior._scope,__file__=__file__,expected_cpus=expected_cpus,prepare_resume=prepare_resume,install_restore_audit=install_restore_audit,restore_identity=restore_identity)
exec(compile(ast.parse(_changed),__file__+':standard_boundary_continuation','exec'),_scope)
run=_scope['run']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"notebook_math_unchanged":true,"source_inverse":true,"resume_runtime_qualified":false}')
