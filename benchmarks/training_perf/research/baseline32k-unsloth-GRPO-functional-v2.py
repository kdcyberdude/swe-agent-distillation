"""Default-off official E2B GRPO training cells, bounded after two steps."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback

UUID='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
WORK=Path('/env/receipts/GRPO-functional-v2-work')
OUTPUT=Path('/env/receipts/GRPO-functional-v2.json')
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
            before='model_name = "unsloth/gemma-4-E2B-it",';after='model_name = "/env/receipts/GRPO-functional-v2-work/model",\n    local_files_only = True,'
            assert source.count(before)==1;source=source.replace(before,after);changes.append(dict(before=before,after=after))
        if isinstance(node,ast.Assign) and 'training_args = GRPOConfig(' in source:
            before='output_dir = "outputs",';after='output_dir = "/env/receipts/GRPO-functional-v2-work/trainer",\n    save_strategy = "no",'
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

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_GRPO_FUNCTIONAL_ROOT_ALLOWED')=='1' and os.environ.get('NVIDIA_VISIBLE_DEVICES')==UUID
    assert os.sched_getaffinity(0)=={44} and os.environ.get('UNSLOTH_ALLOW_CPU')!='1' and Path.cwd()==WORK
    assert all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    assert not OUTPUT.exists()
    package=Path('/env/venv/lib/python3.12/site-packages/trl/import_utils.py')
    assert hashlib.sha256(package.read_bytes()).hexdigest()=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
    began=time.monotonic();result=dict(passed=False,closed=False,stage='readonly_model_view',steps=[],loss_inputs=[],rewards=[],reward_groups=[],
        genuine_GRPO_updates=0,model_dataset_download_bytes=0,qualified_performance_or_quality=False)
    def publish():
        def safe(value):
            if isinstance(value,float) and not math.isfinite(value):return {'nonfinite':str(value)}
            if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):return [safe(v) for v in value]
            return value
        raw=json.dumps(safe(result),indent=2,default=str,allow_nan=False)+'\n';assert len(raw.encode())<=16*2**20
        temporary=OUTPUT.with_suffix('.tmp');temporary.write_text(raw);os.replace(temporary,OUTPUT)
    def stop(signum,*_):raise InterruptedError('Root-owned functional deadline/signal '+str(signum))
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
            model_revision=sidecars['revision'],official_config_sha256=hashlib.sha256((view/'config.json').read_bytes()).hexdigest(),
            official_EOS=config['eos_token_id'],official_quantization_config=config.get('quantization_config'),
            official_torch_dtype=config.get('torch_dtype'),official_text_torch_dtype=config.get('text_config',{}).get('torch_dtype'),
            official_dtype_alias=config.get('dtype'))
        publish();scope={'__name__':'_official_bounded_GRPO_training_cells'};exec(compile(code,str(OFFICIAL)+':training cells','exec'),scope)
        torch=scope['torch'];model=scope['model'];tokenizer=scope['tokenizer'];args=scope['training_args']
        assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        assert args.max_steps==100 and args.warmup_ratio==.1 and args.num_generations==2 and args.loss_type=='bnpo' and not args.use_vllm
        from trl.data_utils import prepare_multimodal_messages
        data_utils=Path('/env/venv/lib/python3.12/site-packages/trl/data_utils.py')
        assert hashlib.sha256(data_utils.read_bytes()).hexdigest()=='bd7aef45dd71485bc3dfc414e2aaa737da5a6538ececf095a27ef58ca4f9c9e7'
        bind_text_processor(tokenizer,prepare_multimodal_messages,result)
        trainable={name:p for name,p in model.named_parameters() if p.requires_grad}
        assert trainable and sum(p.numel()*p.element_size() for p in trainable.values())<=512*2**20
        identity=[]
        for name,p in trainable.items():
            represented=p.detach().to('cpu').contiguous()
            identity.append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype),device=str(p.device),
                initial_sha256=hashlib.sha256(represented.view(torch.uint8).numpy().tobytes()).hexdigest()))
        result.update(stage='trainer',model_class=model.__class__.__module__+'.'+model.__class__.__qualname__,
            model_training_before_trainer=model.training,model_hf_device_map=getattr(model,'hf_device_map',None),
            actual_TF32_matmul=torch.backends.cuda.matmul.allow_tf32,actual_TF32_cudnn=torch.backends.cudnn.allow_tf32,
            actual_Unsloth_mode_flags={k:os.environ.get(k) for k in ('UNSLOTH_ALLOW_CPU','UNSLOTH_DISABLE_STATIC_GENERATION','UNSLOTH_HIGH_PRECISION_LAYERNORM')},
            loaded_4bit=getattr(model,'is_loaded_in_4bit',False),loaded_8bit=getattr(model,'is_loaded_in_8bit',False),
            loaded_dtype_counts={dtype:sum(p.numel() for p in model.parameters() if str(p.dtype)==dtype) for dtype in {str(p.dtype) for p in model.parameters()}},
            trainable_parameters=sum(p.numel() for p in trainable.values()),trainable_tensor_count=len(trainable),
            initial_trainable_identity=identity,
            trainable_devices=sorted({str(p.device) for p in trainable.values()}),actual_model_gradient_checkpointing=getattr(model,'is_gradient_checkpointing',None),
            gradient_checkpointing_function=str(getattr(getattr(model,'model',None),'_gradient_checkpointing_func',None)),
            effective_GRPOConfig={k:getattr(args,k,None) for k in ('max_steps','warmup_ratio','lr_scheduler_type','learning_rate','optim',
                'per_device_train_batch_size','gradient_accumulation_steps','num_generations','max_completion_length','loss_type','mask_truncated_completions','temperature','top_p','top_k','epsilon','epsilon_high','delta','use_vllm','bf16','fp16','seed','save_strategy')},
            default_max_context=scope['max_seq_length'],maximum_prompt_length=int(scope['maximum_length']),
            dataset_rows=len(scope['dataset']),dataset_external_downloads=0,CPU_activation_offload='Official use_gradient_checkpointing=unsloth; effective implementation/device traffic not yet profiled.')
        publish()
        def reward_wrapper(name):
            original=scope[name]
            def wrapped(completions,**kwargs):
                values=original(completions,**kwargs)
                assert len(result['rewards'])<32
                key=hashlib.sha256(json.dumps(completions,sort_keys=True).encode()).hexdigest()
                row=dict(function=name,completion_sha256=key,values=[float(x) for x in values])
                result['rewards'].append(row)
                if name=='function_works':result['reward_groups'].append(dict(completion_sha256=key,components={},coverage_known=True))
                group=result['reward_groups'][-1];group['coverage_known']=group['coverage_known'] and key==group['completion_sha256']
                group['components'][name]=row['values']
                if len(group['components'])==4 and all(len(x)==2 and all(math.isfinite(v) for v in x) for x in group['components'].values()):
                    total=[sum(x[i] for x in group['components'].values()) for i in range(2)]
                    group.update(total_rewards=total,population_std=abs(total[0]-total[1])/2)
                publish();return values
            wrapped.__name__=name;return wrapped
        from transformers import TrainerCallback
        class Audit(TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                self.before={name:p.detach().to('cpu').clone() for name,p in trainable.items()}
                norms=[float(p.grad.detach().float().square().sum()) for p in trainable.values() if p.grad is not None]
                self.gradnorm=sum(norms)**.5
                self.finite=all(bool(torch.isfinite(p.grad).all()) for p in trainable.values() if p.grad is not None)
                self.LR=[group['lr'] for group in kwargs['optimizer'].param_groups]
            def on_optimizer_step(self,args,state,control,**kwargs):
                norm2=0.;changed=0;finite=True
                for name,p in trainable.items():
                    current=p.detach().to('cpu');delta=current.float()-self.before[name].float()
                    norm2+=float(delta.square().sum());changed+=int((delta!=0).sum());finite=finite and bool(torch.isfinite(current).all())
                inputs=result['loss_inputs'][-int(args.gradient_accumulation_steps):]
                coverage=bool(inputs) and all(x['coverage_known'] for x in inputs)
                signal_seen=any(x['finite_advantages'] and x['nonzero_advantages'] and x['active_completion_tokens']>0 for x in inputs) if coverage else None
                genuine=signal_seen and self.finite and finite and self.gradnorm>0 and norm2>0 if coverage else None
                result['steps'].append(dict(step=int(state.global_step)+1,gradient_norm=self.gradnorm,finite_gradients=self.finite,
                    learning_rates=self.LR,parameter_delta_L2=norm2**.5,changed_parameter_coordinates=changed,
                    finite_parameters=finite,actual_nonzero_GRPO_signal=signal_seen,genuine_effective_update=genuine))
                result['genuine_GRPO_updates']+=int(genuine is True);self.before=None;publish()
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step>=2:control.should_training_stop=True
                control.should_save=False;return control
        trainer=scope['GRPOTrainer'](model=model,processing_class=tokenizer,
            reward_funcs=[reward_wrapper(n) for n in ('function_works','no_cheating','correctness_check','speed_check')],
            args=args,train_dataset=scope['dataset'],callbacks=[Audit()])
        original_loss=trainer.compute_loss
        def observed_loss(model,inputs,*a,**k):
            assert len(result['loss_inputs'])<32
            advantage=inputs.get('advantages');mask=inputs.get('completion_mask')
            known=isinstance(advantage,torch.Tensor) and isinstance(mask,torch.Tensor)
            row=dict(coverage_known=known,nonzero_advantages=bool((advantage!=0).any()) if known else None,
                finite_advantages=bool(torch.isfinite(advantage).all()) if known else None,
                advantage_values=advantage.detach().to('cpu').reshape(-1).tolist() if known else None,
                active_completion_tokens=int(mask.sum()) if known else None,model_training=model.training,
                current_reward_group_index=len(result['reward_groups'])-1)
            result['loss_inputs'].append(row);publish();return original_loss(model,inputs,*a,**k)
        trainer.compute_loss=observed_loss
        result.update(stage='training',actual_trainer_class=trainer.__class__.__module__+'.'+trainer.__class__.__qualname__,
            actual_compute_loss_class=original_loss.__qualname__,has_vllm_engine=hasattr(model,'vllm_engine'),
            effective_GRPOConfig_after_trainer={k:getattr(trainer.args,k,None) for k in set(result['effective_GRPOConfig'])|{
                'gradient_checkpointing','gradient_checkpointing_kwargs','generation_batch_size','steps_per_generation',
                'num_iterations','beta','scale_rewards','cast_lm_head_to_fp32','use_transformers_paged'}});publish()
        train_result=trainer.train();torch.cuda.synchronize()
        result.update(stage='complete',actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,
            trainer_log_history=trainer.state.log_history,model_training_after=model.training,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            unknown_update_coverage_count=sum(x['genuine_effective_update'] is None for x in result['steps']),
            passed=len(result['steps'])==2 and trainer.state.global_step==2 and result['genuine_GRPO_updates']>=1,
            scope='Two-step functional slice of official100-step scheduler/default4096 matrix GRPO; patchedoptional-availability/localROtransport/saves-disabled/audits declared. No32K/MFU/convergence/quality claim.')
    except BaseException as error:result.update(passed=False,error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-32768:])
    finally:result.update(closed=True,seconds=time.monotonic()-began);publish()
    print(json.dumps(dict(passed=result['passed'],genuine_GRPO_updates=result['genuine_GRPO_updates'],receipt=str(OUTPUT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"model_dataset_loads":0}')
