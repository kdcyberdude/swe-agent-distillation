"""Unsloth BF16 loader and q/v LoRA, matched to the native six-worker SFT loop."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')


def write(path,value):
    temporary=Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def digest(values):
    import torch
    result=hashlib.sha256()
    for value in values:
        result.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def rank_main(plan,output):
    rank=int(os.environ['LOCAL_RANK'])
    # One visible physical card per worker prevents library-wide CUDA queries
    # from creating five unused contexts on every training device.
    os.environ['CUDA_VISIBLE_DEVICES']=plan['gpu_uuids'][rank]
    os.environ['LOCAL_RANK']='0'
    device=0
    directory=output/f'rank{rank}';directory.mkdir()
    result=dict(passed=False,closed=False,rank=rank,steps=[],arm='unsloth')
    binding=None
    try:
        from unsloth import FastModel
        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel
        from safetensors.torch import load_file,save_file
        from importlib.metadata import version
        from head import selected_logprobs
        torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.cuda.set_device(device)
        dist.init_process_group('nccl')
        uuids=[str(torch.cuda.get_device_properties(i).uuid).lower().removeprefix('gpu-') for i in range(torch.cuda.device_count())]
        if uuids!=[plan['gpu_uuids'][rank].lower().removeprefix('gpu-')]:
            raise ValueError('Actual UUIDs differ from exclusive GPUs0–5')
        result['actual_gpu_uuid']=plan['gpu_uuids'][rank]
        result['versions']={k:version(k) for k in ('torch','transformers','unsloth','unsloth_zoo','peft')}
        model,_=FastModel.from_pretrained(model_name=plan['model_path'],dtype=torch.bfloat16,
            max_seq_length=32768,load_in_4bit=False,full_finetuning=False,
            device_map={'':device},local_files_only=True)
        model=FastModel.get_peft_model(model,target_modules=['q_proj','v_proj'],
            finetune_vision_layers=False,finetune_language_layers=True,finetune_attention_modules=True,
            finetune_mlp_modules=False,r=32,lora_alpha=64,lora_dropout=0,bias='none',
            random_state=7,use_gradient_checkpointing='unsloth')
        initial=load_file(plan['initial_adapter'])
        selected={}
        pattern=re.compile(r'(layers\.\d+\.self_attn\.(?:q_proj|v_proj))\.lora_([AB])\.default\.weight$')
        for name,parameter in model.named_parameters():
            if parameter.requires_grad:
                match=pattern.search(name)
                if match is None:
                    raise ValueError('Unexpected trainable target: '+name)
                key=match[1]+'.lora_'+match[2]
                if key not in initial or parameter.shape!=initial[key].shape:
                    raise ValueError('Native adapter topology mismatch: '+key)
                parameter.data=initial[key].to(device=parameter.device,dtype=torch.bfloat16)
                selected[key]=parameter
        if selected.keys()!=initial.keys():
            raise ValueError('Missing native q/v adapters')
        # Safetensors sorts keys; the original native digest uses module order.
        parameters=[selected[k] for k in plan['adapter_order']]
        if digest(parameters)!=plan['initial_adapter_sha256']:
            raise ValueError('Native initial adapter was not restored exactly')
        result['initial_adapter_sha256']=digest(parameters)
        FastModel.for_training(model,use_gradient_checkpointing='unsloth')
        base=model.get_base_model()
        text,head=base.model.language_model,base.lm_head
        config=base.config.text_config
        class TextPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.text_model=text;self.lm_head=head
            def forward(self,ids):
                return self.text_model(input_ids=ids,use_cache=False).last_hidden_state
        policy=DistributedDataParallel(TextPolicy().to(device),device_ids=[device],broadcast_buffers=False)
        del model,base
        policy.train()
        if {id(p) for p in policy.parameters() if p.requires_grad}!={id(p) for p in parameters}:
            raise ValueError('Only the matched q/v adapters may be trainable')
        result['allocator_config']=os.environ['PYTORCH_ALLOC_CONF']
        result['trainable_inventory']=[dict(name=k,shape=list(p.shape),dtype=str(p.dtype)) for k,p in selected.items()]
        matmul=torch.backends.cuda.matmul
        matmul.allow_tf32=matmul.allow_bf16_reduced_precision_reduction=matmul.allow_fp16_reduced_precision_reduction=False
        if plan.get('attention_compatibility'):
            from attention import EfficientSDPA
            binding=EfficientSDPA(torch,directory);binding.activate()
        data=json.loads(Path(plan['dataset_path']).read_text())
        row=data['examples'][rank]
        ids=torch.tensor(row['input_ids'],device=device,dtype=torch.long)
        positions=torch.arange(row['loss_start'],len(row['input_ids']),device=device)
        optimizer=None
        def pm(action,index):
            if rank==0 and plan['hardware_counters']:
                root=output.parent
                write(root/f'pm-request-{index}.json',dict(action=action,block=0))
                deadline=time.monotonic()+90
                while not (root/f'pm-release-{index}.json').exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError('Unsloth counter rendezvous')
                    time.sleep(.05)
            dist.barrier()
        for repetition in range(1000):
            if repetition<=1:
                with torch.no_grad():
                    for key,p in selected.items():
                        p.copy_(initial[key].to(p.device))
                optimizer=torch.optim.AdamW(parameters,lr=1e-5)
            optimizer.zero_grad(set_to_none=True)
            dist.barrier();torch.cuda.synchronize()
            if repetition==1:
                if binding and set(binding.done)!={256,512}:
                    raise ValueError('Both actual-input FP64 attention screens required')
                pm('start',0)
                clock=[time.monotonic() if rank==0 else None]
                dist.broadcast_object_list(clock,src=0,device=torch.device('cuda',device))
                result['measurement_start']=clock[0];result['measurement_end']=clock[0]+900
            start=time.monotonic()
            result['phase']=f'update{repetition}_forward';write(directory/'result.json',result)
            states=policy(ids.unsqueeze(0)).squeeze(0)
            logprobs=selected_logprobs(states,head,ids,positions,chunk_size=128,softcap=config.final_logit_softcapping)
            loss=-logprobs.sum()*6/data['global_target_tokens']
            result['phase']=f'update{repetition}_backward';write(directory/'result.json',result)
            loss.backward();torch.cuda.synchronize()
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
                raise ValueError('Missing/nonfinite genuine LoRA gradients')
            if any(p.grad is not None for p in policy.parameters() if not p.requires_grad):
                raise ValueError('Frozen base acquired a gradient')
            if repetition>=2 and not any(bool(selected[key].grad.ne(0).any()) for key in selected if key.endswith('lora_A')):
                raise ValueError('Continuous training must exercise LoRA A gradients')
            norm_squared=sum(p.grad.double().square().sum() for p in parameters)
            norm=float(norm_squared.sqrt())
            if not 0<norm<float('inf'):
                raise ValueError('Finite nonzero supervised gradient required')
            with torch.no_grad():
                for p in parameters:
                    p.grad.mul_(min(1.,1./norm))
            optimizer.step();torch.cuda.synchronize();dist.barrier();torch.cuda.synchronize()
            end=time.monotonic()
            result['steps'].append(dict(update=repetition,warmup=repetition==0,start=start,end=end,
                loss_contribution=float(loss.detach())/6,adapter_grad_norm=norm,
                optimizer_step=int(optimizer.state[parameters[0]]['step'])))
            if repetition==0:
                if abs(float(loss.detach())/6-plan['initial_loss_per_rank'][rank])>.02:
                    raise ValueError('Warmup loss differs from the matched native objective')
            write(directory/'result.json',result)
            del states,logprobs,loss
            if repetition:
                stop=[(repetition>=plan['pilot_steps'] if plan['pilot_steps'] else end>=result['measurement_end']) if rank==0 else None]
                dist.broadcast_object_list(stop,src=0,device=torch.device('cuda',device))
                if stop[0]:
                    break
        result['postupdate_adapter_sha256']=digest(parameters)
        if result['postupdate_adapter_sha256']==plan['initial_adapter_sha256']:
            raise ValueError('Optimizer did not update the actual parameters')
        save_file({k:p.detach().cpu().contiguous() for k,p in selected.items()},str(directory/'final-adapter.safetensors'))
        torch.save(optimizer.state_dict(),directory/'optimizer.pt')
        result['phase']='training_complete_exported'
        write(directory/'result.json',result)
        pm('stop',1)
        result.update(passed=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      attention_FP64_screens=binding.done if binding else None)
    except BaseException as error:
        result.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        raise
    finally:
        if binding:binding.close()
        result['closed']=True;write(directory/'result.json',result)
    dist.destroy_process_group()


def run(plan,output):
    if 'LOCAL_RANK' in os.environ:
        return rank_main(plan,output)
    output.mkdir(exist_ok=False)
    command=[sys.executable,'-m','torch.distributed.run','--master-addr=127.0.0.1',
             '--master-port=29511','--nproc-per-node=6','--',
             str(Path(__file__).resolve()),'--plan','/plan.json','--output',str(output)]
    code=subprocess.call(command)
    ranks=[json.loads((output/f'rank{i}/result.json').read_text()) for i in range(6) if (output/f'rank{i}/result.json').exists()]
    write(output/'result.json',dict(passed=code==0 and len(ranks)==6 and all(r['passed'] for r in ranks),
        closed=True,rank_results=len(ranks),exit_code=code))
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raise SystemExit(run(json.loads(a.plan.read_text()),a.output))
