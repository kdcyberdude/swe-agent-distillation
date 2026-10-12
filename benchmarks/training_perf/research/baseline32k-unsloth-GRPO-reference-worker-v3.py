"""Default-off original100-step E2B GRPO reference with bounded declared audits."""
import argparse
import ast
import hashlib
import json
import math
import datetime
import random
import os
from pathlib import Path
import signal
import time
import traceback

UUID='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
WORK=Path('/output/work')
OUTPUT=Path('/output/reference.json')
OFFICIAL=Path('/input/official-GRPO.py')
OFFICIAL_SHA='b999d868be104be8503e6ec6cec5570fb130f0cbd51fe460a5701684dd2bd970'
HELPERS={'generate_random_matrices','calculate_difference','_stdlib_names','check_only_stdlib_imports',
    'time_limit','extract_function','function_works','no_cheating','correctness_check','speed_check'}
ASSIGNMENTS={'max_seq_length','lora_rank','_STDLIB_SET','prompt','benchmarker','dataset','maximum_length','max_completion_length','training_args'}

def program(raw):
    assert hashlib.sha256(raw).hexdigest()==OFFICIAL_SHA
    text=raw.decode();selected=[];changes=[];found=set();tree=ast.parse(text)
    trainer_line=next(node.lineno for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='trainer' for t in node.targets))
    for node in tree.body:
        if node.lineno>=trainer_line:break
        keep=isinstance(node,(ast.Import,ast.ImportFrom))
        if isinstance(node,ast.FunctionDef):keep=node.name in HELPERS;found.add(node.name) if keep else None
        if isinstance(node,ast.ClassDef):keep=node.name in ('TimeoutError','Benchmarker')
        if isinstance(node,ast.Assign):
            names={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
            keep=bool(names & ASSIGNMENTS) or names=={'model','tokenizer'} or names=={'model'}
        if not keep:continue
        first=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])
        source='\n'.join(text.splitlines()[first-1:node.end_lineno])
        if isinstance(node,ast.Assign) and 'model, tokenizer = FastVisionModel.from_pretrained(' in source:
            before='model_name = "unsloth/gemma-4-E2B-it",';after='model_name = "/output/work/model",\n    local_files_only = True,'
            assert source.count(before)==1;source=source.replace(before,after);changes.append(dict(before=before,after=after))
        if isinstance(node,ast.Assign) and 'training_args = GRPOConfig(' in source:
            before='output_dir = "outputs",';after='output_dir = "/output/work/trainer",\n    save_strategy = "no",'
            assert source.count(before)==1;source=source.replace(before,after);changes.append(dict(before=before,after=after))
        selected.append(source)
    assert found==HELPERS and len(changes)==2
    code='\n\n'.join(selected);compile(ast.parse(code),'<exact selected official training cells>','exec')
    assert 'max_steps = 100' in code and 'warmup_ratio = 0.1' in code and 'loss_type = \'bnpo\'' in code
    assert 'fast_inference = False' in code and 'load_in_4bit = False' in code
    return code,changes

def bind_text_processor(processor, prepare, audit):
    """Normalize only text-only tokenized conversations on this processor instance."""
    original=processor.apply_chat_template
    status=dict(scope='Per-instance text-only tokenize=True compatibility; original dataset and template unchanged.',
        processor_class=processor.__class__.__module__+'.'+processor.__class__.__qualname__,
        normalizer=prepare.__module__+'.'+prepare.__qualname__,normalized_calls=0,normalized_messages=0)
    audit['text_processor_compatibility']=status
    def wrapped(conversation,*args,**kwargs):
        if kwargs.get('tokenize') is not True:return original(conversation,*args,**kwargs)
        assert not args and isinstance(conversation,(list,tuple)) and conversation
        batched=isinstance(conversation[0],(list,tuple))
        batches=conversation if batched else [conversation]
        for messages in batches:
            assert isinstance(messages,(list,tuple)) and messages
            for message in messages:
                assert isinstance(message,dict) and message.get('role') in ('user','system','assistant')
                content=message.get('content')
                assert not (message['role']=='system' and isinstance(content,str)), 'String system content has a different structured-template whitespace contract.'
                assert isinstance(content,str) or (isinstance(content,list) and all(
                    isinstance(block,dict) and block.get('type')=='text' and isinstance(block.get('text'),str)
                    for block in content)), 'Only text-only conversational content is admitted.'
        normalized=[prepare(messages,[]) for messages in batches]
        status['normalized_calls']+=1;status['normalized_messages']+=sum(map(len,batches))
        return original(normalized if batched else normalized[0],**kwargs)
    processor.apply_chat_template=wrapped


MAX_STEPS=100
MAX_OUTPUT=512*2**20
MAX_FILE_PAYLOAD=380*2**20
MAX_RECEIPT=32*2**20
MAX_LOSS_ROWS=400
MAX_REWARD_ROWS=800
MAX_SECONDS=7000

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def output_size():
    return sum(p.stat().st_size for p in OUTPUT.parent.rglob('*') if p.is_file() and not p.is_symlink())

def checkpoint(model,optimizer,state,torch,np,label,result,scheduler=None):
    """Initial hashes/RNG and standard final PEFT+optimizer; never full weights."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    started=time.monotonic();directory=WORK/'checkpoints'/label;directory.mkdir(parents=True)
    adapter=get_peft_model_state_dict(model,save_embedding_layers=False)
    assert adapter and all('lora_' in name for name in adapter), 'Only original LoRA tensors admitted'
    adapter_bytes=sum(p.numel()*p.element_size() for p in adapter.values())
    assert adapter_bytes<=MAX_FILE_PAYLOAD
    initial=[]
    if label=='initial':
        for name,p in adapter.items():
            value=p.detach().cpu().contiguous()
            initial.append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype),bytes=p.numel()*p.element_size(),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()))
    tensor_bytes=0
    def cpu(value):
        nonlocal tensor_bytes
        if isinstance(value,torch.Tensor):
            tensor_bytes+=value.numel()*value.element_size();assert tensor_bytes<=MAX_FILE_PAYLOAD
            return value.detach().cpu().contiguous()
        if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
        if isinstance(value,list):return [cpu(v) for v in value]
        if isinstance(value,tuple):return tuple(cpu(v) for v in value)
        return value
    payload=cpu(dict(optimizer=optimizer.state_dict() if optimizer is not None else None,
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        trainer_state=vars(state) if state is not None else None,
        global_step=int(state.global_step) if state is not None else 0,Python_rng=random.getstate(),
        NumPy_rng=np.random.get_state(),Torch_rng=torch.get_rng_state(),CUDA_rng=torch.cuda.get_rng_state_all()))
    predicted=(0 if label=='initial' else adapter_bytes)+tensor_bytes
    assert output_size()+predicted+8*2**20<=MAX_OUTPUT, 'Actual standard checkpoint payload exceeds aggregate budget'
    if label!='initial':
        save_file({name:p.detach().cpu().contiguous() for name,p in adapter.items()},str(directory/'adapter_model.safetensors'),metadata={'format':'pt'})
    model.peft_config['default'].save_pretrained(directory)
    (directory/'checkpoint.json').write_text(json.dumps(dict(label=label,global_step=payload['global_step'],
        initial_adapter_hashes=initial,initial_full_adapter_present=label!='initial',whole_model_saved=False,
        restore_contract='Final standard PEFT adapter_config.json+adapter_model.safetensors; optimizer_rng.pt contains standard optimizer/scheduler/trainer and RNG state. Initial control reconstructs original seeded LoRA and verifies all hashes.',
        exact_mid_step_resume=False),indent=2)+'\n')
    torch.save(payload,directory/'optimizer_rng.pt')
    files=[]
    for path in directory.iterdir():
        assert path.is_file() and path.stat().st_size<=384*2**20
        files.append(dict(path=str(path.relative_to(OUTPUT.parent)),bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert output_size()<=MAX_OUTPUT
    result['checkpoints'].append(dict(label=label,global_step=payload['global_step'],files=files,
        seconds=time.monotonic()-started,adapter_tensor_bytes=adapter_bytes,optimizer_rng_tensor_bytes=tensor_bytes,
        initial_full_adapter_present=label!='initial',scope='standard final LoRA/optimizer/RNG; initial hash+seed control, no full model or exact mid-step resume'))

def heldout(scope,model,tokenizer,torch,result,label):
    """Tiny fixed unseen matrix probe, outside training timing and original reward logic."""
    np=scope['np'];started=time.monotonic();py=random.getstate();numpy=np.random.get_state()
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
    env={k:os.environ.get(k) for k in ('UNSLOTH_RETURN_LOGITS','UNSLOTH_RETURN_HIDDEN_STATES')}
    attributes=[];configs=[];padding=[];seen=set()
    for module in model.modules():
        attributes.append((module,{k:(k in vars(module),getattr(module,k,None)) for k in ('training','gradient_checkpointing','_flag_for_generation')}))
        config=getattr(module,'config',None)
        if config is not None and id(config) not in seen:
            seen.add(id(config));configs.append((config,'use_cache' in vars(config),getattr(config,'use_cache',None)))
        saved=getattr(module,'_saved_temp_tokenizer',None)
        if saved is not None:padding.append((saved,saved.padding_side))
    row=dict(label=label,started_UTC=utc(),kind='fixed unseen matrix instances, same task prompt; not held-out prompts or broad convergence',
        generation=dict(do_sample=False,max_new_tokens=512,max_time_seconds=90,soft_time_bound=True),matrices=[],passed=None)
    result['heldout'].append(row)
    try:
        text=tokenizer.apply_chat_template([{'role':'user','content':scope['prompt'].strip()}],tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(images=None,text=text,return_tensors='pt').to('cuda')
        with torch.no_grad():
            output=model.generate(**inputs,do_sample=False,max_new_tokens=512,max_time=90)
        torch.cuda.synchronize()
        ids=output.sequences if hasattr(output,'sequences') else output
        response=tokenizer.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
        row.update(completion=response,completion_sha256=hashlib.sha256(response.encode()).hexdigest(),output_tokens=int(ids.shape[1]-inputs['input_ids'].shape[1]))
        function=scope['extract_function'](response)
        ok,info=scope['check_only_stdlib_imports'](function) if function is not None else (False,{'error':'no function'})
        row['function_accepted']=bool(ok and 'error' not in info)
        if row['function_accepted']:
            matmul=scope['create_locked_down_function'](function)
            for seed,n in ((19191,8),(29292,16)):
                item=dict(seed=seed,n=n,timeout_seconds=2);row['matrices'].append(item)
                try:
                    np.random.seed(seed)
                    A,Al,B,Bl=scope['generate_random_matrices'](seed=seed,n=n)
                    item.update(A_sha256=hashlib.sha256(A.tobytes()).hexdigest(),B_sha256=hashlib.sha256(B.tobytes()).hexdigest())
                    with scope['time_limit'](2):pred=matmul(Al.copy(),Bl.copy())
                    amax,mse=scope['calculate_difference'](pred,np.matmul(A,B))
                    tolerance=float(100*np.finfo(np.float64).eps)
                    item.update(amax=float(amax),mse=float(mse),tolerance=tolerance,
                        passed=bool(math.isfinite(amax) and math.isfinite(mse) and amax<tolerance and mse<tolerance))
                except Exception as error:item.update(passed=False,error=type(error).__name__+': '+str(error)[:1024])
            row['passed']=all(x['passed'] for x in row['matrices'])
        else:row['passed']=False
    except Exception as error:row.update(passed=None,error=type(error).__name__+': '+str(error)[:2048])
    finally:
        # generate() calls Unsloth for_inference; restore its full training route, then exact prior flags/configs.
        if hasattr(model,'for_training'):model.for_training(use_gradient_checkpointing=getattr(model,'_unsloth_gradient_checkpointing',True))
        for module,values in attributes:
            for key,(existed,value) in values.items():
                if existed:setattr(module,key,value)
                elif key in vars(module):delattr(module,key)
        for config,existed,value in configs:
            if existed:config.use_cache=value
            elif 'use_cache' in vars(config):delattr(config,'use_cache')
        for saved,value in padding:saved.padding_side=value
        for key,value in env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        random.setstate(py);np.random.set_state(numpy);torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
        row.update(seconds=time.monotonic()-started,closed_UTC=utc(),RNG_restored=True,
            actual_rng_equal=bool(random.getstate()==py and np.array_equal(np.random.get_state()[1],numpy[1]) and
                torch.equal(torch.get_rng_state(),cpu_rng) and all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),gpu_rng))))
        assert row['actual_rng_equal']

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_GRPO_REFERENCE_ROOT_ALLOWED')=='1' and os.environ.get('NVIDIA_VISIBLE_DEVICES')==UUID
    assert os.sched_getaffinity(0)=={0,1,2,3} and os.environ.get('UNSLOTH_ALLOW_CPU')!='1' and Path.cwd()==WORK
    assert all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    assert not OUTPUT.exists()
    package=Path('/env/venv/lib/python3.12/site-packages/trl/import_utils.py')
    assert hashlib.sha256(package.read_bytes()).hexdigest()=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
    began=time.monotonic();model=None;trainer=None;scope={}
    result=dict(schema='baseline32k_unsloth_GRPO_reference_actual_v3',passed=False,closed=False,stage='readonly_model_view',
        started_UTC=utc(),steps=[],loss_inputs=[],rewards=[],reward_groups=[],generation=[],rollouts=[],training_calls=[],heldout=[],checkpoints=[],
        verified_genuine_GRPO_updates=0,model_dataset_download_bytes=0,qualified_performance_or_quality=False,
        MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,broader_convergence_qualification=False,
        timing_scope='Host monotonic call/step wall intervals. Nested intervals cannot be summed. They include declared observer overhead; no kernel-active or CUDA time claim.')
    def publish():
        def safe(value):
            if isinstance(value,float) and not math.isfinite(value):return {'nonfinite':str(value)}
            if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):return [safe(v) for v in value]
            return value
        raw=json.dumps(safe(result),indent=2,default=str,allow_nan=False)+'\n';assert len(raw.encode())<=MAX_RECEIPT
        assert output_size()+len(raw.encode())<=MAX_OUTPUT
        temporary=OUTPUT.with_suffix('.tmp');temporary.write_text(raw);os.replace(temporary,OUTPUT)
    def deadline():assert time.monotonic()-began<MAX_SECONDS, 'Root-owned7000s consumer bound'
    def stop(signum,*_):raise InterruptedError('Root-owned reference deadline/signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        view=WORK/'model';view.mkdir()
        assert (Path('/native-model')/'model.safetensors').stat().st_size==10246621918
        assert (Path('/native-model')/'tokenizer.json').stat().st_size==32169626
        for name in ('model.safetensors','tokenizer.json'):(view/name).symlink_to(Path('/native-model')/name)
        sidecars=json.loads(Path('/input/sidecars.json').read_text())
        for item in sidecars['actual_sidecars']:
            source=Path('/official-sidecars')/item['filename'];raw=source.read_bytes()
            assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
            (view/item['filename']).symlink_to(source)
        config=json.loads((view/'config.json').read_text());assert config.get('quantization_config') is None and config['eos_token_id']==106
        code,changes=program(OFFICIAL.read_bytes());result.update(stage='official_load_LoRA_and_dataset',source_changes=changes,
            model_revision=sidecars['revision'],official_config_sha256=hashlib.sha256((view/'config.json').read_bytes()).hexdigest(),official_EOS=config['eos_token_id'])
        publish();scope={'__name__':'_official_bounded_GRPO_training_cells'};exec(compile(code,str(OFFICIAL)+':training cells','exec'),scope)
        torch=scope['torch'];np=scope['np'];model=scope['model'];tokenizer=scope['tokenizer'];args=scope['training_args']
        assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        assert args.max_steps==100 and args.warmup_ratio==.1 and args.num_generations==2 and args.loss_type=='bnpo' and not args.use_vllm
        from trl.data_utils import prepare_multimodal_messages
        data_utils=Path('/env/venv/lib/python3.12/site-packages/trl/data_utils.py')
        assert hashlib.sha256(data_utils.read_bytes()).hexdigest()=='bd7aef45dd71485bc3dfc414e2aaa737da5a6538ececf095a27ef58ca4f9c9e7'
        bind_text_processor(tokenizer,prepare_multimodal_messages,result)
        trainable={name:p for name,p in model.named_parameters() if p.requires_grad}
        assert trainable and all('lora_' in name for name in trainable)
        trainable_bytes=sum(p.numel()*p.element_size() for p in trainable.values());assert trainable_bytes<=MAX_OUTPUT-32*2**20
        result.update(stage='trainer',model_class=model.__class__.__module__+'.'+model.__class__.__qualname__,
            model_hf_device_map=getattr(model,'hf_device_map',None),actual_TF32_matmul=torch.backends.cuda.matmul.allow_tf32,
            actual_TF32_cudnn=torch.backends.cudnn.allow_tf32,loaded_4bit=getattr(model,'is_loaded_in_4bit',False),
            trainable_parameters=sum(p.numel() for p in trainable.values()),trainable_tensor_count=len(trainable),trainable_bytes=trainable_bytes,
            trainable_devices=sorted({str(p.device) for p in trainable.values()}),actual_model_gradient_checkpointing=getattr(model,'is_gradient_checkpointing',None),
            default_max_context=scope['max_seq_length'],maximum_prompt_length=int(scope['maximum_length']),dataset_rows=len(scope['dataset']),
            CPU_activation_offload='Official checkpointing=unsloth; effective residency unknown until measured.',
            effective_GRPOConfig={k:getattr(args,k,None) for k in ('max_steps','warmup_ratio','lr_scheduler_type','learning_rate','optim',
                'per_device_train_batch_size','gradient_accumulation_steps','num_generations','max_completion_length','loss_type','mask_truncated_completions',
                'temperature','top_p','top_k','epsilon','epsilon_high','delta','use_vllm','bf16','fp16','seed','save_strategy')})
        def reward_wrapper(name):
            original=scope[name]
            def wrapped(completions,**kwargs):
                deadline();started=time.monotonic();values=original(completions,**kwargs)
                assert len(result['rewards'])<MAX_REWARD_ROWS
                raw=json.dumps(completions,sort_keys=True).encode();assert len(raw)<=256*2**10
                key=hashlib.sha256(raw).hexdigest()
                row=dict(function=name,completion_sha256=key,values=[float(x) for x in values],seconds=time.monotonic()-started,closed_UTC=utc())
                result['rewards'].append(row)
                if name=='function_works':result['reward_groups'].append(dict(completion_sha256=key,completions=completions,components={},coverage_known=True))
                group=result['reward_groups'][-1];group['coverage_known']=group['coverage_known'] and key==group['completion_sha256']
                group['components'][name]=row['values']
                if len(group['components'])==4:
                    assert all(len(x)==2 and all(math.isfinite(v) for v in x) for x in group['components'].values())
                    total=[sum(x[i] for x in group['components'].values()) for i in range(2)]
                    group.update(total_rewards=total,population_std=abs(total[0]-total[1])/2,closed_UTC=utc());publish()
                return values
            wrapped.__name__=name;return wrapped
        from transformers import TrainerCallback
        class Audit(TrainerCallback):
            first_effective_verified=False
            first_candidate_attempted=False
            def on_step_begin(self,args,state,control,**kwargs):
                deadline();assert state.global_step<MAX_STEPS;self.step_started=time.monotonic();self.step_UTC=utc()
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                self.LR=[float(group['lr']) for group in kwargs['optimizer'].param_groups]
                eligible=result['loss_inputs'][-int(args.gradient_accumulation_steps):]
                signal=any(x['coverage_known'] and x['finite_advantages'] and x['nonzero_advantages'] and x['active_completion_tokens']>0 for x in eligible)
                first_candidate=not self.first_candidate_attempted and any(x>0 for x in self.LR) and signal
                self.audit=first_candidate or state.global_step+1==MAX_STEPS
                if first_candidate:self.first_candidate_attempted=True
                self.before=None;self.gradnorm=None;self.finite=None
                if self.audit:
                    self.before={name:p.detach().cpu().clone() for name,p in trainable.items()}
                    norms=[float(p.grad.detach().float().square().sum()) for p in trainable.values() if p.grad is not None]
                    self.gradnorm=sum(norms)**.5
                    self.finite=all(bool(torch.isfinite(p.grad).all()) for p in trainable.values() if p.grad is not None)
            def on_optimizer_step(self,args,state,control,**kwargs):
                norm2=None;changed=None;finite=None
                if self.audit:
                    norm2=0.;changed=0;finite=True
                    for name,p in trainable.items():
                        current=p.detach().cpu();delta=current.float()-self.before[name].float()
                        norm2+=float(delta.square().sum());changed+=int((delta!=0).sum());finite=finite and bool(torch.isfinite(current).all())
                inputs=result['loss_inputs'][-int(args.gradient_accumulation_steps):]
                coverage=len(inputs)==int(args.gradient_accumulation_steps) and all(x['coverage_known'] for x in inputs)
                signal_seen=any(x['finite_advantages'] and x['nonzero_advantages'] and x['active_completion_tokens']>0 for x in inputs) if coverage else None
                genuine=bool(signal_seen and self.finite and finite and self.gradnorm>0 and norm2>0) if coverage and self.audit else None
                result['steps'].append(dict(step=int(state.global_step)+1,gradient_norm=self.gradnorm,finite_gradients=self.finite,
                    learning_rates=self.LR,parameter_delta_L2=norm2**.5 if norm2 is not None else None,changed_parameter_coordinates=changed,
                    finite_parameters=finite,actual_nonzero_GRPO_signal=signal_seen,genuine_effective_update=genuine,
                    parameter_audit_performed=self.audit,loss_input_rows=len(inputs)))
                if genuine is True:self.first_effective_verified=True;result['verified_genuine_GRPO_updates']+=1
                if self.audit and state.global_step+1<MAX_STEPS:assert genuine is True, 'First positive-LR/nonzero-signal update failed actual delta audit'
                self.before=None
            def on_step_end(self,args,state,control,**kwargs):
                assert state.global_step<=MAX_STEPS
                result['steps'][-1].update(started_UTC=self.step_UTC,closed_UTC=utc(),wall_seconds=time.monotonic()-self.step_started)
                if state.global_step>=MAX_STEPS:control.should_training_stop=True
                control.should_save=False;publish();return control
        trainer=scope['GRPOTrainer'](model=model,processing_class=tokenizer,
            reward_funcs=[reward_wrapper(n) for n in ('function_works','no_cheating','correctness_check','speed_check')],
            args=args,train_dataset=scope['dataset'],callbacks=[Audit()])
        original_loss=trainer.compute_loss
        def observed_loss(model,inputs,*a,**k):
            deadline();assert len(result['loss_inputs'])<MAX_LOSS_ROWS
            advantage=inputs.get('advantages');mask=inputs.get('completion_mask');prompt_mask=inputs.get('prompt_mask')
            known=isinstance(advantage,torch.Tensor) and isinstance(mask,torch.Tensor)
            row=dict(coverage_known=known,nonzero_advantages=bool((advantage!=0).any()) if known else None,
                finite_advantages=bool(torch.isfinite(advantage).all()) if known else None,
                advantage_values=advantage.detach().cpu().reshape(-1).tolist() if known else None,
                active_completion_tokens=int(mask.sum()) if known else None,
                prompt_tokens=int(prompt_mask.sum()) if isinstance(prompt_mask,torch.Tensor) else None,
                completion_slots=int(inputs['completion_ids'].numel()) if isinstance(inputs.get('completion_ids'),torch.Tensor) else None,
                model_training=model.training,current_reward_group_index=len(result['reward_groups'])-1,started_UTC=utc())
            result['loss_inputs'].append(row);started=time.monotonic()
            try:return original_loss(model,inputs,*a,**k)
            finally:row.update(host_call_seconds=time.monotonic()-started,closed_UTC=utc())
        trainer.compute_loss=observed_loss
        def observe_method(obj,name,rows):
            original=getattr(obj,name)
            def wrapped(*a,**k):
                deadline();assert len(rows)<MAX_LOSS_ROWS
                row=dict(started_UTC=utc(),status='entered');rows.append(row);started=time.monotonic()
                try:
                    value=original(*a,**k);row['status']='returned'
                    if name=='generate':
                        ids=value.sequences if hasattr(value,'sequences') else value
                        incoming=k.get('input_ids',a[0] if a else None)
                        if isinstance(ids,torch.Tensor) and isinstance(incoming,torch.Tensor):
                            row.update(batch_rows=int(ids.shape[0]),prompt_slots=int(incoming.numel()),
                                output_token_slots=int(ids.shape[0]*(ids.shape[1]-incoming.shape[1])),slots_not_EOS_filtered=True)
                    return value
                finally:row.update(host_call_seconds=time.monotonic()-started,closed_UTC=utc())
            setattr(obj,name,wrapped)
            return original
        result.update(actual_trainer_class=trainer.__class__.__module__+'.'+trainer.__class__.__qualname__,
            actual_compute_loss_class=original_loss.__qualname__,has_vllm_engine=hasattr(model,'vllm_engine'),
            effective_GRPOConfig_after_trainer={k:getattr(trainer.args,k,None) for k in set(result['effective_GRPOConfig'])|{
                'gradient_checkpointing','gradient_checkpointing_kwargs','generation_batch_size','steps_per_generation','num_iterations','beta',
                'scale_rewards','cast_lm_head_to_fp32','use_transformers_paged'}},
            observer_labels=['host_wall_step','host_wall_generation','host_wall_rollout_score','host_wall_training_step','original_reward_wall',
                'loss_mask_and_advantages','parameter_delta_first_effective_and_terminal_only','initial_hash_rng_control_and_standard_final_adapter_optimizer_rng',
                'bounded_fixed_matrix_pre_post_outside_training'])
        assert args.max_steps==MAX_STEPS and args.num_generations==2
        heldout(scope,model,tokenizer,torch,result,'before');publish();deadline()
        checkpoint(model,None,trainer.state,torch,np,'initial',result);publish()
        original_generate=observe_method(model,'generate',result['generation'])
        observe_method(trainer,'_generate_and_score_completions',result['rollouts'])
        observe_method(trainer,'training_step',result['training_calls'])
        result.update(stage='training',training_started_UTC=utc());publish();training_started=time.monotonic()
        try:train_result=trainer.train()
        finally:
            torch.cuda.synchronize();result.update(training_wall_seconds=time.monotonic()-training_started,training_closed_UTC=utc())
        result.update(actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,
            trainer_log_history=trainer.state.log_history,model_training_after=model.training,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            unknown_update_coverage_count=sum(x['genuine_effective_update'] is None for x in result['steps']),
            actual_optimizer_calls=len(result['steps']),actual_rollout_calls=len(result['rollouts']),
            useful_active_completion_tokens=sum(x['active_completion_tokens'] or 0 for x in result['loss_inputs']),
            actual_prompt_tokens=sum(x['prompt_tokens'] or 0 for x in result['loss_inputs']))
        assert trainer.state.global_step==MAX_STEPS and len(result['steps'])==MAX_STEPS
        assert result['verified_genuine_GRPO_updates']>=1 and result['steps'][-1]['parameter_audit_performed'] and result['steps'][-1]['finite_parameters']
        checkpoint(model,trainer.optimizer,trainer.state,torch,np,'final',result,trainer.lr_scheduler);publish()
        # Detach the generation observer for the separately scoped after-probe.
        model.generate=original_generate
        heldout(scope,model,tokenizer,torch,result,'after')
        result.update(stage='complete',passed=True,
            scope='Actual original100-step/default4096 matrix GRPO with declared localRO/compat/audit/eval changes. No32K/MFU/whole-native-GRPO/quality or convergence claim.',
            learning_curve='Actual per-step trainer logs,original reward components/variance,masked tokens and verified first/terminal deltas; completion alone does not prove convergence.')
    except BaseException as error:
        result.update(passed=False,error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-32768:])
        if trainer is not None:result['actual_global_step']=int(trainer.state.global_step)
        try:
            if model is not None and trainer is not None and not any(x['label']=='final' for x in result['checkpoints']):
                checkpoint(model,trainer.optimizer,trainer.state,scope['torch'],scope['np'],'final-partial',result,trainer.lr_scheduler)
        except BaseException as saved:result['partial_checkpoint_error']=type(saved).__name__+': '+str(saved)[:2048]
    finally:
        result.update(closed=True,closed_UTC=utc(),seconds=time.monotonic()-began,output_regular_file_bytes=output_size())
        publish()
    print(json.dumps(dict(passed=result['passed'],actual_global_step=result.get('actual_global_step'),
        verified_genuine_GRPO_updates=result['verified_genuine_GRPO_updates'],receipt=str(OUTPUT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"model_dataset_loads":0}')
