"""Default-off two-update native31B QAT32K functional screen on physical GPUs0,1,5; concurrent timings are diagnostic."""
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

UUIDS=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']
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
            before='model_name = "unsloth/gemma-4-E2B-it",';after='model_name = "/native-model",\n    local_files_only = True,'
            assert source.count(before)==1;source=source.replace(before,after);changes.append(dict(before=before,after=after))
        if isinstance(node,ast.Assign) and 'training_args = GRPOConfig(' in source:
            before='output_dir = "outputs",';after='output_dir = "/output/work/trainer",\n    save_strategy = "no",'
            assert source.count(before)==1;source=source.replace(before,after);changes.append(dict(before=before,after=after))
        selected.append(source)
    assert found==HELPERS and len(changes)==2
    code='\n\n'.join(selected)
    for before,after in [('max_seq_length = 4096','max_seq_length = 32768'),
        ('load_in_4bit = False,','load_in_4bit = True,\n    load_in_8bit = False,\n    dtype = torch.bfloat16,'),
        ('    local_files_only = True,','    local_files_only = True,\n    device_map = \"unsloth_balanced\",\n    device_map_planner_kwargs = PLANNER_KWARGS,\n    offload_embedding = False,\n    offload_layers = None,\n    use_gradient_checkpointing = True,'),
        ('use_gradient_checkpointing = \"unsloth\",','use_gradient_checkpointing = True,\n    offload_layers = None,')]:
        assert code.count(before)==1;code=code.replace(before,after);changes.append(dict(before=before,after=after))
    compile(ast.parse(code),'<exact selected official training cells>','exec')
    assert 'max_steps = 100' in code and 'warmup_ratio = 0.1' in code and 'loss_type = \'bnpo\'' in code
    assert 'fast_inference = False' in code and 'load_in_4bit = True' in code and 'dtype = torch.bfloat16' in code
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
SCREEN_STEPS=2
MAX_OUTPUT=2*2**30
MAX_FILE_PAYLOAD=1120*2**20
MAX_FILE_RLIMIT=1126*2**20
MAX_RECEIPT=32*2**20
MAX_LOSS_ROWS=400
MAX_REWARD_ROWS=800
MAX_SECONDS=900

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def output_size():
    return sum(p.stat().st_size for p in OUTPUT.parent.rglob('*') if p.is_file() and not p.is_symlink())

def checkpoint(model,optimizer,state,torch,np,label,result,scheduler=None):
    """Initial hashes/RNG and standard final PEFT+optimizer; never full weights."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    started=time.monotonic();directory=WORK/'checkpoints'/label;directory.mkdir(parents=True)
    from unsloth.models.compressed_tensors_int4 import adapter_only_state_dict
    with adapter_only_state_dict():adapter=get_peft_model_state_dict(model,save_embedding_layers=False)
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
        assert path.is_file() and path.stat().st_size<=MAX_FILE_RLIMIT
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
        synchronize_devices(torch)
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


def synchronize_devices(torch):
    for device in range(3):torch.cuda.synchronize(device)

def gpu_setup():
    import torch
    assert torch.cuda.device_count()==3 and os.environ.get('WORLD_SIZE','1')=='1'
    assert os.environ.get('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS')=='1'
    devices=[];budgets={}
    for device,expected in enumerate(UUIDS):
        prop=torch.cuda.get_device_properties(device)
        assert str(prop.uuid).removeprefix('GPU-').lower()==expected.removeprefix('GPU-').lower()
        assert (prop.major,prop.minor)==(12,0), 'Three admitted SM120 GPUs required'
        free,total=torch.cuda.mem_get_info(device);budget=min(free,total)-2*2**30;assert budget>8*2**30
        budgets[device]=budget
        devices.append(dict(logical=device,UUID=expected,name=prop.name,SM=[prop.major,prop.minor],total_bytes=total,free_bytes=free,planner_budget_bytes=budget))
    peers={(str(i)+':'+str(j)):bool(torch.cuda.can_device_access_peer(i,j)) for i in range(3) for j in range(3) if i!=j}
    assert all(peers.values()), 'All directed peers required; no host-staging fallback admitted'
    return dict(max_memory=budgets,prefer_head_device=0),dict(devices=devices,P2P_capability=peers,P2P_wire_bandwidth=None)

def placement_audit(model,optimizer,result,label):
    params=[];buffers=[];parameter_objects=[];buffer_objects=[];states=[]
    for name,p in model.named_parameters(remove_duplicate=False):
        parameter_objects.append((name,p))
        params.append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype),device=str(p.device),bytes=p.numel()*p.element_size(),trainable=p.requires_grad))
    for name,p in model.named_buffers(remove_duplicate=False):
        constant=(name.endswith(('inv_freq','original_inv_freq')) and p.numel()<=4096) or (name.endswith('weight_shape') and p.numel()<=4 and not p.is_floating_point())
        buffer_objects.append((name,p,constant))
        buffers.append(dict(name=name,shape=list(p.shape),dtype=str(p.dtype),device=str(p.device),bytes=p.numel()*p.element_size(),CPU_rotary_constant=bool(p.device.type=='cpu' and name.endswith(('inv_freq','original_inv_freq')) and constant),CPU_packed_shape_metadata=bool(p.device.type=='cpu' and name.endswith('weight_shape') and constant)))
    mapping=getattr(model,'hf_device_map',None)
    actual={p.device.index for _,p in parameter_objects if p.device.type=='cuda'}
    row=dict(label=label,hf_device_map={k:str(v) for k,v in mapping.items()} if isinstance(mapping,dict) else None,
        actual_hf_device_map_present=mapping is not None,actual_parameter_CUDA_indices=sorted(actual),
        parameters=params,buffers=buffers,optimizer_tensors=states,tied_embedding_head=None,
        CPU_rotary_and_tiny_packed_shape_constants_metadata_not_activation_offload=True,
        scope='Original runtime map if present, never injected; actual parameter devices independently prove or reject three-card residency. Complete inventory retained before guards; not simultaneous compute or wire-path proof.')
    result['placement_audits'].append(row)
    for name,p in parameter_objects:assert p.device.type=='cuda', 'NonCUDA weight '+name
    for name,p,constant in buffer_objects:assert p.device.type=='cuda' or (p.device.type=='cpu' and constant), 'Unqualified nonCUDA buffer '+name
    def index(value):
        if isinstance(value,int) and not isinstance(value,bool):return value
        text=str(value);assert text.startswith('cuda:') or text.isdigit(), 'NonCUDA mappedmodule'
        return int(text.split(':')[-1])
    if mapping is not None:
        assert isinstance(mapping,dict), 'Malformed original runtime device map'
        mapped={index(value) for value in mapping.values()};assert mapped==set(range(3)), 'Actual supplied map must use all3GPUs'
    assert actual==set(range(3)), 'Actual parameters must use all3GPUs'
    inp=model.get_input_embeddings().weight;out=model.get_output_embeddings().weight
    tied=bool(inp.device==out.device and inp.data_ptr()==out.data_ptr())
    assert tied, 'Original tiedembedding/head alias must remain'
    row.update(tied_embedding_head=True,embedding_device=str(inp.device),head_device=str(out.device))
    if optimizer is not None:
        def visit(value,key,param):
            if hasattr(value,'device') and hasattr(value,'numel'):
                step_scalar=key.endswith('/step') and value.numel()==1
                states.append(dict(key=key,device=str(value.device),bytes=value.numel()*value.element_size(),CPU_step_scalar=bool(value.device.type=='cpu' and step_scalar)))
                assert value.device==param.device or (value.device.type=='cpu' and step_scalar), 'Optimizer tensor offload '+key
            elif isinstance(value,dict):
                for k,v in value.items():visit(v,key+'/'+str(k),param)
            elif isinstance(value,(list,tuple)):
                for k,v in enumerate(value):visit(v,key+'/'+str(k),param)
        for ordinal,(param,state) in enumerate(optimizer.state.items()):visit(state,'param'+str(ordinal),param)

def install_kv_audit(model,result):
    seen=set();handles=[]
    def check(module,args,kwargs):
        cache=kwargs.get('past_key_values',args[3] if len(args)>3 else None)
        shared=getattr(cache,'shared_layers',{}) if cache is not None else {}
        index=getattr(module,'kv_shared_layer_index',None)
        if index in shared:
            key,value=shared[index];assert key.device.type==value.device.type=='cuda', 'BorrowedKV onCPU'
            target=module.q_proj.weight.device
            identity=(module.layer_idx,str(key.device),str(value.device),str(target))
            if identity not in seen:
                seen.add(identity);assert len(seen)<=64
                result['shared_kv_devices'].append(dict(layer=module.layer_idx,producer_layer=index,key_device=str(key.device),value_device=str(value.device),query_weight_device=str(target),
                    route='Pinned originalforward .to(query_states.device); capability audited, profiler payloadroute stillunknown'))
    for module in model.modules():
        if getattr(module,'is_kv_shared_layer',False):handles.append(module.register_forward_pre_hook(check,with_kwargs=True))
    return handles

def activation_guard(torch,result):
    def pack(value):
        count=value.numel();key=str(value.device);result['saved_tensor_devices'][key]=result['saved_tensor_devices'].get(key,0)+1
        if count and value.is_floating_point():
            if value.device.type!='cuda' and 'rejected_saved_tensor_metadata' not in result:
                try:stride=list(value.stride())
                except RuntimeError:stride=None
                result['rejected_saved_tensor_metadata']=dict(device=key,shape=list(value.shape),stride=stride,
                    dtype=str(value.dtype),numel=count,nbytes=count*value.element_size(),requires_grad=value.requires_grad,
                    layout=str(value.layout),tensor_class=type(value).__module__+'.'+type(value).__qualname__,
                    caller_stack=[dict(filename=row.filename,lineno=row.lineno,function=row.name)
                        for row in traceback.extract_stack(limit=17)[:-1]],
                    scope='First rejected nonempty floating saved tensor metadata only; logical bytes, no tensor values, copies or storage-residency inference.')
            assert value.device.type=='cuda', 'Nonempty floating activation saved onCPU'
        return value.detach()
    return torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value)


GENERATION_PROFILE_HELPER_SHA='1ae6ae27dce897293a9f77c9600289c5a7a31d85429a8d50f72cf6508e327b4b'

def bind_generation_profile_from_pinned_source(torch,model,result):
    """Diagnostic-only native training-generation observer, installed after heldout/checkpoint."""
    import importlib.util
    path=Path('/input/generation-profiler-helper.py')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==GENERATION_PROFILE_HELPER_SHA
    spec=importlib.util.spec_from_file_location('_owned_generation_profile10',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    result['generation_profile_binding']=dict(helper_sha256=GENERATION_PROFILE_HELPER_SHA,trace_max_bytes=16*2**20,
        additional_output_limit_bytes=32*2**20,aggregate_output_limit_bytes=MAX_OUTPUT,
        scope='First actual training-generation only; profiler overhead/stop synchronization diagnostic, no timing baseline or MFU promotion.')
    return helper.bind_generation_profile(torch,model,result,OUTPUT.parent/'generation-first-training.trace.json')

FUNCTIONAL_GUARD_AST_SHA='cbedee1910dc0ae9208918989c50540ca8df8fe0f49037602d59df9167a24f44'

def functional_observer_basis():
    """Fresh root-pinned metadata joins completed composed probe before model retry."""
    basis=json.loads((Path('/input')/'functional-observer-basis.json').read_text())
    assert basis['schema']=='baseline32k_unsloth_func_observer_basis_v1'
    assert basis['native_composed_probe_revision']>=3, 'Only corrected composed probe v3 or later may gate admission'
    assert basis['guard_AST_sha256']==FUNCTIONAL_GUARD_AST_SHA and basis['native_functional_class_AST_sha256']==FUNCTIONAL_CLASS_AST_SHA
    assert basis['actual_probe_guard_AST_sha256']==FUNCTIONAL_PROBE_GUARD_AST_SHA and basis['reused_probe_requires_absent_removed_key'] is True
    proof_path=Path('/input/unused-metadata-routing-proof.json')
    assert hashlib.sha256(proof_path.read_bytes()).hexdigest()==basis['unused_metadata_route_CPUproof_sha256']
    proof=json.loads(proof_path.read_text())
    assert proof['passed'] and proof['new_guard_AST_sha256']==FUNCTIONAL_GUARD_AST_SHA and proof['old_probe_guard_AST_sha256']==FUNCTIONAL_PROBE_GUARD_AST_SHA
    assert proof['key_absent_OP3_args_and_math_unchanged'] and proof['worker']['sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert basis['actual_native_composed_probe_passed'] and basis['old_global_hook_negative_proved'] and basis['CUDA_boundary_negatives_rejected']
    assert basis['compiled_opaque_kernel_internal_residency_qualified'] is False
    assert basis['candidate_worker_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return basis

FUNCTIONAL_CLASS_AST_SHA='b3bc89fb1de943412a5e81d78818e66b292bd02d34af55c129915ec763bf1985'

FUNCTIONAL_PROBE_GUARD_AST_SHA='95d784d4dc06c60fc18fc8e1b1374662cfe51b1c47f807c2d2e356709e35e134'
FUNCTIONAL_LOSS_AST_SHA='9fbc414ca596a63bd9b491ec041c91e8112a5243c1ebab94388ab5be8bcea12b'

def functional_metadata_source_gate(function):
    """Prove the one removed padding key cannot be read or forwarded by native loss."""
    import inspect
    source=inspect.getsource(function);tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='grpo_compute_loss')
    assert hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()==FUNCTIONAL_LOSS_AST_SHA
    assert node.args.kwarg.arg=='kwargs'
    parents={child:parent for parent in ast.walk(node) for child in ast.iter_child_nodes(parent)};keys=[]
    for value in ast.walk(node):
        if isinstance(value,ast.Name) and value.id=='kwargs':
            parent=parents[value];call=parents[parent]
            assert isinstance(value.ctx,ast.Load) and isinstance(parent,ast.Attribute) and parent.attr=='get'
            assert isinstance(call,ast.Call) and call.func is parent and call.args and isinstance(call.args[0],ast.Constant) and isinstance(call.args[0].value,str)
            keys.append(call.args[0].value)
    assert keys and 'max_left_pad' not in keys
    return dict(loss_AST_sha256=FUNCTIONAL_LOSS_AST_SHA,literal_kwargs_get_keys=sorted(set(keys)),all_kwargs_uses_literal_get=True,
        removed_key='max_left_pad',removed_key_unused_by_native_loss=True,wholesale_kwargs_forward_or_return=False)

def functional_loss_metadata_route(torch,args,kwargs,result):
    """Drop only source-proven unused padding metadata; preserve caller and all math inputs."""
    extra=args[11] if len(args)>11 else kwargs.get('extra_kwargs')
    if not isinstance(extra,dict) or 'max_left_pad' not in extra:return args,kwargs
    value=extra['max_left_pad'];entry=dict(keypath='args[11].max_left_pad' if len(args)>11 else 'kwargs.extra_kwargs.max_left_pad',
        Python_type=type(value).__module__+'.'+type(value).__qualname__,removed_key='max_left_pad',tensor_values_read=False)
    if isinstance(value,torch.Tensor):
        entry['tensor_metadata']=dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),numel=value.numel(),requires_grad=value.requires_grad)
    rows=result.setdefault('unused_functional_metadata_routes',[]);assert len(rows)<MAX_LOSS_ROWS*16;rows.append(entry)
    routed_extra=dict(extra);del routed_extra['max_left_pad']
    if len(args)>11:
        routed_args=list(args);routed_args[11]=routed_extra;return tuple(routed_args),kwargs
    routed_kwargs=dict(kwargs);routed_kwargs['extra_kwargs']=routed_extra;return args,routed_kwargs

def functional_cuda_boundary(torch,values,result,label):
    """Metadata-only native functional inputs/savedgradient/outputs; no inner hooks."""
    tensors=[]
    def visit(value):
        if isinstance(value,torch.Tensor):tensors.append(value)
        elif isinstance(value,(list,tuple)):
            for item in value:visit(item)
        elif isinstance(value,dict):
            for item in value.values():visit(item)
    visit(values);assert len(tensors)<=64
    rows=[dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),numel=value.numel(),requires_grad=value.requires_grad) for value in tensors]
    status=result.setdefault('functional_boundary_guard',dict(counts={},last={},scope='Native functional inputs, ctx.save_for_backward gradient, returned outputs/backward. Intermediate/opaque compiled-kernel residency andphysicalwire traffic unknown; no savedhooks insidetorch.func.'))
    status['counts'][label]=status['counts'].get(label,0)+1;assert status['counts'][label]<=MAX_LOSS_ROWS*16
    status['last'][label]=rows
    for value,row in zip(tensors,rows):
        if value.numel() and value.device.type!='cuda':
            result['rejected_functional_boundary']=dict(label=label,tensor=row)
            raise AssertionError('Native functional computational tensor must remainCUDA')

def functional_forward_with_guard(torch,original,ctx,args,kwargs,result):
    args,kwargs=functional_loss_metadata_route(torch,args,kwargs,result)
    functional_cuda_boundary(torch,(args,kwargs),result,'forward_inputs')
    output=original(ctx,*args,**kwargs)
    functional_cuda_boundary(torch,output,result,'forward_outputs')
    return output

def functional_backward_with_guard(torch,original,ctx,args,kwargs,result):
    functional_cuda_boundary(torch,ctx.saved_tensors,result,'saved_gradient')
    functional_cuda_boundary(torch,(args,kwargs),result,'backward_inputs')
    output=original(ctx,*args,**kwargs)
    functional_cuda_boundary(torch,output,result,'backward_outputs')
    return output

def bind_computational_guards(torch,model,trainer,result):
    """Isolated-consumer hooks only model/head; no hooks surround functional loss."""
    import functools
    import inspect
    import sys
    namespace=vars(sys.modules[trainer.__class__.__module__]);loss_class=namespace['UnslothEfficientGRPO']
    node=next(x for x in ast.parse(inspect.getsource(loss_class)).body if isinstance(x,ast.ClassDef) and x.name=='UnslothEfficientGRPO')
    assert hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()==FUNCTIONAL_CLASS_AST_SHA
    result['unused_functional_metadata_source']=functional_metadata_source_gate(namespace['grpo_compute_loss'])
    owners=[module for module in model.modules() if module.__class__.__name__=='Gemma4TextModel'];assert len(owners)==1
    owner=owners[0];original_model=owner.forward;original_forward=loss_class.forward;original_backward=loss_class.backward
    status=dict(model_forward_calls=0,model_forward_owner='Unique owned Gemma4TextModel below top-level Accelerate unwrap',loss_class_AST_sha256=FUNCTIONAL_CLASS_AST_SHA,restored=False,
        saved_hook_scope='Only actual model.forward and normalhead calls; hookcontexts exit before nativefunctional loss. Functional boundarygradient/output guarded separately. No wholepipeline offload-proof claim.')
    result['computational_guard_scopes']=status
    @functools.wraps(original_model)
    def model_forward(*args,**kwargs):
        status['model_forward_calls']+=1
        with activation_guard(torch,result):return original_model(*args,**kwargs)
    @functools.wraps(original_forward)
    def forward(ctx,*args,**kwargs):return functional_forward_with_guard(torch,original_forward,ctx,args,kwargs,result)
    @functools.wraps(original_backward)
    def backward(ctx,*args,**kwargs):return functional_backward_with_guard(torch,original_backward,ctx,args,kwargs,result)
    owner.forward=model_forward;loss_class.forward=staticmethod(forward);loss_class.backward=staticmethod(backward)
    def restore():
        assert owner.forward is model_forward and loss_class.forward is forward and loss_class.backward is backward
        owner.forward=original_model;loss_class.forward=staticmethod(original_forward);loss_class.backward=staticmethod(original_backward);status['restored']=True
    return restore

HEAD_HELPER_AST_SHA='9f6bff6228a6dc59258ba1f3c5003dd8a30dffe6ecabd0100ec709536094f53b'
OP2_REFERENCE_SHA='23a59bb2c8954850ee7b9fff71b0aeee3568682aa883038c8ed7b0f9311ea22c'
OP2_READOUT_SHA='9d6bc62e00297455a23ac114f9ac6708df15b0ef73bcb46cd69069e95cc772f9'
OP2_WORKER_SHA='1073469d11841f8c63214d53d27010837e84350a1648f5fa747f69771857271a'


def head_operation_basis():
    """Candidate operation passed; overall eager-control failure remains explicit."""
    for filename,sha in [('head-operation-reference.json',OP2_REFERENCE_SHA),('head-operation-readout.json',OP2_READOUT_SHA),('head-operation-worker.py',OP2_WORKER_SHA)]:
        assert hashlib.sha256((Path('/input')/filename).read_bytes()).hexdigest()==sha,filename
    actual=json.loads((Path('/input')/'head-operation-reference.json').read_text())
    readout=json.loads((Path('/input')/'head-operation-readout.json').read_text())
    assert actual['closed'] is True and actual['passed'] is False and readout['overall_worker_passed'] is False
    assert actual['actual_compiled_native_graphroute_confirmed'] and not actual['CPU_tensor_nodes_in_candidate_graphs']
    for row in actual['cases'][2:]:
        assert row['reference_tolerances_passed'] and row['actual_compiled_route_without_fallback']
        assert not row['fallback_state']['eager'] and not row['fallback_state']['pending_eager'] and row['fallback_state']['compiler_off'] is False
    assert actual['cases'][3]['repeat_output_equal'] and actual['cases'][3]['repeat_gradient_equal']
    assert readout['candidate_operation_predeclared_limits_passed'] is True
    assert actual['declared_tolerances']['input_gradient_max_abs']==.001 and not actual['cases'][1]['input_gradient_reference_error']['passed']
    return dict(reference_sha256=OP2_REFERENCE_SHA,readout_sha256=OP2_READOUT_SHA,worker_sha256=OP2_WORKER_SHA,
        candidate_operation_predeclared_limits_passed=True,overall_operation_screen_passed=False,
        eager_control_outlier=readout['significant_control_outlier'],
        qualification='Root-authorized functional compatibility pilot only; no wholepipeline numerical, trainingquality, MFU or bestperformance promotion.')


def bind_head_specialization(torch,trainer,result):
    """Specialize only the exact retained head helper; restore config after each call."""
    import inspect
    import sys
    from unsloth_zoo.temporary_patches.common import _maybe_compile
    from unsloth_zoo.temporary_patches.utils import unwrap_already_compiled
    module=sys.modules[trainer.__class__.__module__];namespace=vars(module)
    name='chunked_hidden_states_selective_log_softmax';original=namespace[name]
    bare=unwrap_already_compiled(original);source=inspect.getsource(bare)
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
    assert hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()==HEAD_HELPER_AST_SHA
    assert len(node.decorator_list)==1 and node.decorator_list[0].func.id=='_maybe_compile'
    prior=torch._dynamo.config.specialize_float;assert prior is False
    state=dict(module=module.__name__,helper=name,helper_AST_sha256=HEAD_HELPER_AST_SHA,outside_specialize_float=prior,
        calls=0,exception_calls=0,compilation_wrapper_constructed_under_specialize_true=False,
        original_helper_restored=False,configuration_restored=True,
        scope='Only one helper global in this single-trainer isolated consumer generated module, restored at terminal. Head decorator construction/call only; model/attention compiler setting outside remains originalFalse. Fixed30math and strictCPUfloat rejection unchanged.')
    result['head_only_float_specialization']=state
    try:
        torch._dynamo.config.specialize_float=True
        compiled=_maybe_compile(dynamic=True,fullgraph=True,options=namespace['torch_compile_options'])(bare)
        state['compilation_wrapper_constructed_under_specialize_true']=True
    finally:torch._dynamo.config.specialize_float=prior
    def scoped(*args,**kwargs):
        previous=torch._dynamo.config.specialize_float
        assert previous is prior and not torch.compiler.is_compiling(), 'Head-only configuration must begin outside any model/compiler trace'
        state['calls']+=1;assert state['calls']<=MAX_LOSS_ROWS
        try:
            torch._dynamo.config.specialize_float=True;state['configuration_restored']=False
            with activation_guard(torch,result):return compiled(*args,**kwargs)
        except BaseException:
            state['exception_calls']+=1;raise
        finally:
            torch._dynamo.config.specialize_float=previous;state['configuration_restored']=True
    namespace[name]=scoped
    def restore():
        assert namespace[name] is scoped and torch._dynamo.config.specialize_float is prior
        namespace[name]=original;state['original_helper_restored']=True
    return restore

NATIVE_METHOD_SOURCE_SHA='2a8bb6002dc50d9dba4a51f0766a2d89e0856090a7bcf8468f75a325d6f96c57'
NATIVE_WRAPPER_SOURCE_SHA='ffdc3afe332bfa3304b7bcf293ee9dd590fbba3c0fcb4d7e8be2194851869d1c'

def native_method_sources(text):
    """Change only integer stopping and direct PAD; all original method math is retained."""
    tree=ast.parse(text)
    owner=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='_UnslothGRPOTrainer')
    changes={
        '_generate_single_turn':[
            ('**generate_inputs, generation_config=self.generation_config, disable_compile=True',
             '**generate_inputs, generation_config=self.generation_config, pad_token_id=self.pad_token_id, disable_compile=True'),
            ('is_eos = completion_ids == self.eos_token_id',
             'is_eos = (completion_ids == self._native_stop_ids[0]) | (completion_ids == self._native_stop_ids[1]) | (completion_ids == self._native_stop_ids[2])')],
        '_generate':[('eos_and_pad = [self.eos_token_id, self.pad_token_id]',
                      'eos_and_pad = [*self._native_stop_ids, self.pad_token_id]')],
        '_generate_and_score_completions':[('eos_and_pad = [self.eos_token_id, self.pad_token_id]',
                      'eos_and_pad = [*self._native_stop_ids, self.pad_token_id]')]}
    methods=[];receipts=[];originals=[]
    for name,edits in changes.items():
        node=next(node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name==name)
        assert not node.decorator_list
        source=ast.get_source_segment(text,node);changed=source
        for before,after in edits:
            assert changed.count(before)==1,(name,before)
            changed=changed.replace(before,after)
        inverse=changed
        for before,after in reversed(edits):inverse=inverse.replace(after,before)
        assert inverse==source
        methods.append(ast.parse(changed).body[0]);originals.append(ast.parse(source).body[0])
        receipts.append(dict(method=name,original_SHA256=hashlib.sha256(source.encode()).hexdigest(),
            changed_SHA256=hashlib.sha256(changed.encode()).hexdigest(),inverse_exact=True,edits=edits))
    return methods,receipts,originals

def bind_native_stops(trainer,result):
    """Private methods/closures only; preserve original class cell and restore-training wrapper."""
    import copy
    from types import FunctionType,MethodType
    native=Path('/native-model/generation_config.json').read_bytes()
    assert hashlib.sha256(native).hexdigest()=='70110aa886fa7ee25ce47346d102dd29ca5f967500490b4362fc72068e1db70a'
    config=json.loads(native);stops=tuple(config['eos_token_id']);assert stops==(1,106,50) and config['pad_token_id']==0
    assert trainer.eos_token_id==1 and trainer.pad_token_id==0 and trainer.mask_truncated_completions is True
    assert not trainer.use_vllm and not trainer.use_transformers_paged and not trainer.tools
    cores={};wrappers={}
    for name in ('_generate_single_turn','_generate','_generate_and_score_completions'):
        fn=getattr(trainer,name).__func__
        if name=='_generate_and_score_completions':
            assert getattr(fn,'_unsloth_restore_training_wrapped',False) and fn.__code__.co_freevars==('original',)
            raw=Path(fn.__code__.co_filename).read_bytes();assert hashlib.sha256(raw).hexdigest()==NATIVE_WRAPPER_SOURCE_SHA
            wrappers[name]=fn;fn=fn.__closure__[0].cell_contents
        assert fn.__name__==name
        raw=Path(fn.__code__.co_filename).read_bytes();assert hashlib.sha256(raw).hexdigest()==NATIVE_METHOD_SOURCE_SHA
        cores[name]=fn
    assert all(fn.__globals__ is cores['_generate_single_turn'].__globals__ for fn in cores.values())
    text=raw.decode();methods,edits,original_methods=native_method_sources(text)
    owner=next(node for node in ast.parse(text).body if isinstance(node,ast.ClassDef) and node.name=='_UnslothGRPOTrainer')
    changed=text
    for receipt in edits:
        node=next(node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name==receipt['method'])
        source=ast.get_source_segment(text,node);candidate=source
        for before,after in receipt['edits']:candidate=candidate.replace(before,after)
        assert changed.count(source)==1;changed=changed.replace(source,candidate)
    from types import CodeType
    def child(code,name):
        matches=[item for item in code.co_consts if isinstance(item,CodeType) and item.co_name==name]
        assert len(matches)==1,(name,len(matches));return matches[0]
    original_class_code=child(compile(text,str(Path(cores['_generate_single_turn'].__code__.co_filename)),'exec',dont_inherit=True),'_UnslothGRPOTrainer')
    candidate_class_code=child(compile(changed,str(Path(cores['_generate_single_turn'].__code__.co_filename))+':native-stop-private','exec',dont_inherit=True),'_UnslothGRPOTrainer')
    def signature(code):
        return (code.co_code,code.co_exceptiontable,code.co_names,code.co_varnames,code.co_freevars,
            tuple(signature(x) if isinstance(x,CodeType) else x for x in code.co_consts))
    candidate_codes={}
    preflight=result.setdefault('native_stop_binding_preflight',[])
    for name,original in cores.items():
        expected=child(original_class_code,name);actual=original.__code__
        actual_signature=signature(actual);expected_signature=signature(expected)
        equal={field:a==b for field,a,b in zip(('co_code','co_exceptiontable','co_names','co_varnames','co_freevars','co_constants'),actual_signature,expected_signature)}
        assert len(preflight)<3
        preflight.append(dict(method=name,compiler_context='Full pinned module compiled without executing imports or statements',
            actual_code_SHA256=hashlib.sha256(actual.co_code).hexdigest(),expected_code_SHA256=hashlib.sha256(expected.co_code).hexdigest(),
            signature_components_equal=equal,all_equal=all(equal.values())))
        assert all(equal.values()), 'Actual method bytecode differs from full pinned generated source '+name
        candidate_codes[name]=child(candidate_class_code,name)
    def rebuild(original,code,closure):
        assert code.co_freevars==original.__code__.co_freevars
        fn=FunctionType(code,original.__globals__,original.__name__,original.__defaults__,closure)
        fn.__kwdefaults__=original.__kwdefaults__;fn.__annotations__=original.__annotations__.copy()
        fn.__dict__.update(original.__dict__);fn.__qualname__=original.__qualname__
        return fn
    updated={}
    for name,original in cores.items():
        fn=rebuild(original,candidate_codes[name],original.__closure__)
        if name in wrappers:
            outer=wrappers[name]
            cell=(lambda value:lambda:value)(fn).__closure__[0]
            fn=rebuild(outer,outer.__code__,(cell,))
        updated[name]=fn
    status=dict(native_stop_ids=list(stops),native_PAD=0,original_scalar_trainer_EOS=trainer.eos_token_id,
        original_tokenizer_EOS=getattr(trainer.processing_class,'eos_token_id',None),original_tokenizer_PAD=getattr(trainer.processing_class,'pad_token_id',None),
        original_method_source_SHA256=NATIVE_METHOD_SOURCE_SHA,original_wrapper_source_SHA256=NATIVE_WRAPPER_SOURCE_SHA,
        instance_private_source_edits=edits,original_class_cells_preserved=True,original_restore_training_wrapper_preserved=True,
        mask_truncated_completions=True,calls=[],scope='Native stopping/PAD baseline correctness; no generation-time or training-quality claim.')
    result['native_stop_contract']=status
    original_single=updated['_generate_single_turn']
    def witnessed(self,*args,**kwargs):
        assert len(status['calls'])<32
        row=dict(status='entered',started_UTC=utc());status['calls'].append(row);started=time.monotonic()
        try:
            value=original_single(self,*args,**kwargs)
            prompts,completions=value[:2];assert len(prompts)==len(completions)<=16
            rows=[]
            for index,(prompt,ids) in enumerate(zip(prompts,completions)):
                first=next((i for i,token in enumerate(ids) if token in stops),None)
                assert first is None or first==len(ids)-1, 'Inclusive first native stop must terminate the cropped row'
                rows.append(dict(row=index,prompt_tokens=len(prompt),completion_tokens=len(ids),
                    first_native_stop_index=first,native_stop_token=ids[first] if first is not None else None,
                    last_token=ids[-1] if ids else None,truncated=(ids[-1] not in (*stops,0)) if ids else None,
                    scope='Existing post-crop CPU IDs only; no every-token CUDA copy/cache witness.'))
            row.update(status='returned',rows=rows);return value
        except BaseException as error:
            row.update(status='error',error=type(error).__name__+': '+str(error)[:2048]);raise
        finally:row.update(host_call_seconds=time.monotonic()-started,closed_UTC=utc())
    updated['_generate_single_turn']=witnessed
    trainer._native_stop_ids=stops
    trainer.generation_config=copy.deepcopy(trainer.generation_config)
    trainer.generation_config.eos_token_id=list(stops);trainer.generation_config.pad_token_id=0
    trainer.generation_kwargs=dict(trainer.generation_kwargs or {},eos_token_id=list(stops),pad_token_id=0)
    for name,fn in updated.items():setattr(trainer,name,MethodType(fn,trainer))
    assert trainer.eos_token_id==1 and trainer.pad_token_id==0 and trainer.mask_truncated_completions is True
    return status

EXPECTED_VERSIONS={'unsloth':'2026.10.3','unsloth_zoo':'2026.10.3','transformers':'5.8.0','compressed_tensors':'0.17.0',
    'loguru':'0.7.3','trl':'0.28.0','peft':'0.18.0','accelerate':'1.12.0','torch':'2.13.0+cu130','triton':'3.7.1'}
FULL_LOCK_SHA='3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890'
RUNTIME_SOURCES=('unsloth/models/vision.py','unsloth/models/loader_utils.py','unsloth/models/compressed_tensors_bnb.py',
    'unsloth/models/compressed_tensors_int4.py','unsloth/kernels/int4_packed.py','unsloth_zoo/device_map_planner.py',
    'transformers/models/gemma4/modeling_gemma4.py','transformers/quantizers/quantizer_compressed_tensors.py','peft/tuners/lora/layer.py','trl/import_utils.py','trl/data_utils.py')

def runtime_gate(gate,site,version):
    assert gate['schema']=='baseline32k_unsloth_large_runtime_gate_v1' and gate['passed_CPU_install_dependencies'] is True
    assert gate['package_count']==103 and gate['full_lock_sha256']==FULL_LOCK_SHA
    actual={name:version(name) for name in EXPECTED_VERSIONS};assert actual==EXPECTED_VERSIONS
    refs=[]
    for name in RUNTIME_SOURCES:
        raw=(site/name).read_bytes();digest=hashlib.sha256(raw).hexdigest()
        assert digest==gate['installed_source_sha256'][name], 'Fresh installed source mismatch '+name
        refs.append(dict(relative_path=name,bytes=len(raw),sha256=digest))
    for key in ('install_receipt','source_export'):
        item=gate[key];raw=Path(item['inside_path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['sha256']
    return dict(actual_versions=actual,full_lock_sha256=FULL_LOCK_SHA,installed_sources=refs,
        CPU_install_dependencies_passed=True,GPU_import_model_kernel_grad_qualification='Outcomes of this authorized first screen; not prerequisites relabeled as passed')

def native_metadata(metadata,root,header_raw):
    assert metadata['schema']=='baseline32k_unsloth_native_QAT_model_metadata_v1'
    assert metadata['weight']['stat'][2]==23265352448 and metadata['tokenizer']['stat'][2]==32169626
    for key,name in (('weight','model.safetensors'),('tokenizer','tokenizer.json')):
        stat=(root/name).stat();expected=metadata[key]['stat']
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==expected, 'Fresh native bind stat mismatch '+name
    for item in metadata['sidecars']:
        name=item['name'];assert name in ('config.json','generation_config.json','processor_config.json','tokenizer_config.json','chat_template.jinja')
        raw=(root/name).read_bytes();assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
    raw=(root/'config.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
    config=json.loads(raw);quant=config['quantization_config'];assert quant['quant_method']=='compressed-tensors' and quant['format']=='pack-quantized'
    assert quant['config_groups']
    for group in quant['config_groups'].values():
        weight=group['weights'];assert weight['num_bits']==4 and weight['group_size']==32 and weight['symmetric'] is True and weight['strategy']=='group'
    assert len(header_raw)==metadata['weight']['header_bytes'] and hashlib.sha256(header_raw).hexdigest()==metadata['weight']['header_sha256']
    header=json.loads(header_raw);names={name.removesuffix('.weight_packed') for name in header if name.endswith('.weight_packed')}
    dtype={'I32':'torch.int32','I64':'torch.int64','BF16':'torch.bfloat16','F32':'torch.float32'}
    modules=[]
    for name in sorted(names):
        weights={}
        for suffix in ('weight_packed','weight_scale','weight_zero_point','weight_g_idx'):
            item=header.get(name+'.'+suffix)
            if item is not None:weights[suffix]=dict(shape=item['shape'],dtype=dtype[item['dtype']])
        assert {'weight_packed','weight_scale'}<=set(weights)
        modules.append(dict(name=name,weights=weights))
    assert len(modules)==410, 'Original 31B packed inventory must be410 modules'
    return config,modules

def packed_audit(model,torch,native,result,label,prior=None):
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear
    from unsloth.kernels.int4_packed import Int4QuantState
    expected={x['name']:x['weights'] for x in native['quantized_modules']};actual={};rows=[];dense=[]
    ignored=json.loads((Path('/native-model')/'config.json').read_text())['quantization_config']['ignore']
    def canonical(name):return name.removeprefix('base_model.model.').removesuffix('.base_layer')
    for name,module in model.named_modules():
        key=canonical(name)
        assert module.__class__.__name__ not in ('Linear4bit','Params4bit'), 'NF4/BNB requantized module fallback '+name
        if isinstance(module,Int4PackedLinear):
            assert key in expected and key not in actual, 'Unbound or duplicate packed module '+key
            qs=module.quant_state;assert isinstance(qs,Int4QuantState) and qs.bits==4 and qs.group_size==32 and qs.dtype==torch.bfloat16
            assert module.weight is module._parameters['weight_packed'] and module.weight.quant_state is qs and qs.scale is module._parameters['weight_scale']
            identities=[];items={}
            for suffix,item in expected[key].items():
                p=module._parameters[suffix];assert p is not None and p.device.type=='cuda' and not p.requires_grad
                assert list(p.shape)==item['shape'] and str(p.dtype)==item['dtype'], 'Original packed/scales shape or dtype changed '+name+'.'+suffix
                if suffix=='weight_packed':assert p.dtype==torch.int32
                items[suffix]=dict(shape=list(p.shape),dtype=str(p.dtype),device=str(p.device),bytes=p.numel()*p.element_size())
                identities.append((suffix,p.data_ptr(),p._version,str(p.device),str(p.dtype)))
            assert not any(p.requires_grad for p in module.parameters()), 'Trainable original QAT base/scales'
            actual[key]=identities;rows.append(dict(name=key,quant_state_shape=list(qs.shape),bits=qs.bits,group_size=qs.group_size,dtype=str(qs.dtype),
                layout=qs.layout,weights=items,base_and_scales_frozen=True,scope='Original header shape/dtype and frozen identity; lossless layout repack permitted, no persistent dense-base or NF4 fallback'))
        elif isinstance(module,torch.nn.Linear) and 'lora_' not in name:
            assert any(key==value or key.endswith('.'+value) for value in ignored), 'Unqualified persistent dense QAT linear '+name
            dense.append(dict(name=key,dtype=str(module.weight.dtype),device=str(module.weight.device),original_config_ignored=True))
    assert set(actual)==set(expected), 'Missing original packed QAT modules'
    if prior is not None:assert actual==prior, 'Frozen packed base/scales changed during GRPO'
    result.setdefault('packed_audits',[]).append(dict(label=label,modules=rows,original_ignored_dense_modules=dense,packed_module_count=len(rows)))
    return actual

def install_gradient_audit(model,torch,result):
    """One actual decoder-input and one LoRA parameter gradient per observed device; no arithmetic changes."""
    rows={'LoRA_parameter_gradients':[],'decoder_input_gradients':[],
        'scope':'Bounded passive tensor hooks on actual decoder inputs and actual LoRA parameters. Finite/nonzero flow evidence, not numerical VJP accuracy or all-layer coverage.'}
    result['gradient_audit']=rows;handles=[];inputs_seen=set();parameters_seen=set();layers_seen=set()
    def observe(value,key,name):
        assert value.device.type=='cuda' and value.numel()>0
        row=dict(name=name,shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),
            finite=bool(torch.isfinite(value).all()),L2=float(value.detach().float().norm()))
        assert row['finite'] and len(rows[key])<64;rows[key].append(row);return value
    for name,param in model.named_parameters():
        if 'lora_B' in name and 'language_model.layers.' in name and param.requires_grad and param.device.index not in parameters_seen:
            parameters_seen.add(param.device.index)
            handles.append(param.register_hook(lambda gradient,name=name:observe(gradient,'LoRA_parameter_gradients',name)))
    def pre(module,args,kwargs,name):
        value=kwargs.get('hidden_states',args[0] if args else None)
        if isinstance(value,torch.Tensor) and value.requires_grad and value.device.index not in inputs_seen:
            inputs_seen.add(value.device.index);assert len(inputs_seen)<=3
            handles.append(value.register_hook(lambda gradient,name=name:observe(gradient,'decoder_input_gradients',name)))
    for name,module in model.named_modules():
        if module.__class__.__name__=='Gemma4TextDecoderLayer':
            parameters=list(module.parameters());device=parameters[0].device.index if parameters else None
            if device not in layers_seen:
                layers_seen.add(device);handles.append(module.register_forward_pre_hook(lambda m,a,k,name=name:pre(m,a,k,name),with_kwargs=True))
    assert handles, 'No real gradient observer route prepared'
    return handles


def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_LARGE_SHARDED_V10_ROOT_ALLOWED')=='1' and os.environ.get('NVIDIA_VISIBLE_DEVICES')==','.join(UUIDS) and os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(UUIDS)
    actual_cpu_ids=sorted(os.sched_getaffinity(0))
    expected_cpu_ids=[int(value) for value in os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')]
    assert len(actual_cpu_ids)==4 and set(actual_cpu_ids)<=set(range(26)) and actual_cpu_ids==expected_cpu_ids, 'Root-assigned CPU affinity must match exact four-core queue allocation'
    assert os.environ.get('UNSLOTH_ALLOW_CPU')!='1' and Path.cwd()==WORK
    assert all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    assert not OUTPUT.exists()
    began=time.monotonic();model=None;trainer=None;scope={};restore_head=None;restore_guards=None;restore_generation_profile=None
    result=dict(schema='baseline32k_unsloth_large_GRPO32K_sharded_actual_v10',passed=False,closed=False,stage='native_QAT_metadata_and_environment_gate',placement_audits=[],saved_tensor_devices={},sequence_occupancy=[],shared_kv_devices=[],
        started_UTC=utc(),actual_CPU_ids=actual_cpu_ids,steps=[],loss_inputs=[],rewards=[],reward_groups=[],generation=[],rollouts=[],training_calls=[],heldout=[],checkpoints=[],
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
    def deadline():assert time.monotonic()-began<MAX_SECONDS, 'Root-owned900s sharded consumer bound'
    def stop(signum,*_):raise InterruptedError('Root-owned reference deadline/signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        from importlib.metadata import version
        gate_raw=Path('/input/large-runtime-gates.json').read_bytes()
        gate=json.loads(gate_raw)
        result['runtime_identity']=runtime_gate(gate,Path('/env/venv/lib/python3.12/site-packages'),version)
        metadata_raw=Path('/input/native-QAT-metadata.json').read_bytes()
        assert hashlib.sha256(metadata_raw).hexdigest()==gate['native_metadata_sha256']
        native=json.loads(metadata_raw);header_raw=Path('/input/native-QAT-header.json').read_bytes()
        config,quantized_modules=native_metadata(native,Path('/native-model'),header_raw)
        native['quantized_modules']=quantized_modules
        code,changes=program(OFFICIAL.read_bytes());result.update(stage='official_load_LoRA_and_dataset',source_changes=changes,
            native_metadata_sha256=hashlib.sha256(metadata_raw).hexdigest(),native_model_metadata=native,
            original_QAT_config_sha256=hashlib.sha256((Path('/native-model')/'config.json').read_bytes()).hexdigest(),original_model_EOS=config.get('eos_token_id'))
        planner,hardware=gpu_setup();result['hardware']=hardware
        publish();scope={'__name__':'_official_bounded_GRPO_training_cells','PLANNER_KWARGS':planner};exec(compile(code,str(OFFICIAL)+':training cells','exec'),scope)
        torch=scope['torch'];np=scope['np'];model=scope['model'];tokenizer=scope['tokenizer'];args=scope['training_args']
        placement_audit(model,None,result,'after_load_and_LoRA')
        packed_control=packed_audit(model,torch,native,result,'after_load_and_LoRA')
        gradient_handles=install_gradient_audit(model,torch,result)
        kv_handles=install_kv_audit(model,result)
        assert scope['max_seq_length']==32768 and getattr(model,'_unsloth_gradient_checkpointing',None) is True
        assert args.max_steps==100 and args.warmup_ratio==.1 and args.num_generations==2 and args.loss_type=='bnpo' and not args.use_vllm
        from trl.data_utils import prepare_multimodal_messages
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
            CPU_activation_offload='Derived checkpointing=True; embedding/layer offload disabled; saved floating activations require CUDA. Actual transfer traffic remains unprofiled.',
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
                deadline();assert state.global_step<SCREEN_STEPS;self.step_started=time.monotonic();self.step_UTC=utc()
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                self.LR=[float(group['lr']) for group in kwargs['optimizer'].param_groups]
                eligible=result['loss_inputs'][-int(args.gradient_accumulation_steps):]
                signal=any(x['coverage_known'] and x['finite_advantages'] and x['nonzero_advantages'] and x['active_completion_tokens']>0 for x in eligible)
                first_candidate=not self.first_candidate_attempted and any(x>0 for x in self.LR) and signal
                self.audit=first_candidate or state.global_step+1==SCREEN_STEPS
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
                if self.audit and state.global_step+1<SCREEN_STEPS:assert genuine is True, 'First positive-LR/nonzero-signal update failed actual delta audit'
                self.before=None
                placement_audit(model,kwargs['optimizer'],result,'after_optimizer_'+str(state.global_step+1))
            def on_step_end(self,args,state,control,**kwargs):
                assert state.global_step<=SCREEN_STEPS
                result['steps'][-1].update(started_UTC=self.step_UTC,closed_UTC=utc(),wall_seconds=time.monotonic()-self.step_started)
                if state.global_step>=SCREEN_STEPS:control.should_training_stop=True
                control.should_save=False;publish();return control
        trainer=scope['GRPOTrainer'](model=model,processing_class=tokenizer,
            reward_funcs=[reward_wrapper(n) for n in ('function_works','no_cheating','correctness_check','speed_check')],
            args=args,train_dataset=scope['dataset'],callbacks=[Audit()])
        bind_native_stops(trainer,result)
        result['head_operation_basis']=head_operation_basis()
        result['functional_observer_basis']=functional_observer_basis()
        restore_head=bind_head_specialization(scope['torch'],trainer,result)
        restore_guards=bind_computational_guards(scope['torch'],model,trainer,result)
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
                if name=='generate':
                    gc=k.get('generation_config',getattr(obj,'generation_config',None))
                    row.update(requested_EOS=getattr(gc,'eos_token_id',None),requested_PAD_config=getattr(gc,'pad_token_id',None),requested_PAD_kwarg=k.get('pad_token_id'),witness_scope='Entered-call config/kwargs only; no sampling/cache/device-timestamp assertion.')
                try:
                    value=original(*a,**k);row['status']='returned'
                    if name=='_generate_single_turn':
                        assert isinstance(value,tuple) and len(value)==4
                        prompts,completions=value[:2];assert len(prompts)==len(completions)
                        row['sequence_occupancy']=[dict(row=i,prompt_tokens=len(p),completion_tokens=len(c),combined_tokens=len(p)+len(c)) for i,(p,c) in enumerate(zip(prompts,completions))]
                        assert all(x['combined_tokens']<=32768 for x in row['sequence_occupancy'])
                        result['sequence_occupancy'].append(dict(call=len(rows),rows=row['sequence_occupancy'],scope='Existing TRL CPU lists, through actualtrainerEOS inclusive; not extraCUDAcopies'))
                    if name=='generate':
                        generation_config=k.get('generation_config')
                        row['effective_EOS']=getattr(generation_config,'eos_token_id',k.get('eos_token_id'))
                        row['effective_PAD']=getattr(generation_config,'pad_token_id',k.get('pad_token_id'))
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
        assert model.peft_config['default'].r==32 and model.peft_config['default'].lora_alpha==64
        heldout(scope,model,tokenizer,torch,result,'before');publish();deadline()
        checkpoint(model,None,trainer.state,torch,np,'initial',result);publish()
        original_generate=observe_method(model,'generate',result['generation'])
        result['single_turn_calls']=[]
        observe_method(trainer,'_generate_single_turn',result['single_turn_calls'])
        placement_audit(model,None,result,'after_trainer')
        assert not trainer.args.use_vllm and trainer.args.num_generations==2 and trainer.args.generation_batch_size==2
        assert trainer.args.steps_per_generation==2 and trainer.args.gradient_accumulation_steps==2
        result['EOS_contract']=dict(trainer_EOS=trainer.eos_token_id,tokenizer_EOS=getattr(tokenizer,'eos_token_id',None),
            original_model_EOS=config.get('eos_token_id'),original_generation_EOS=json.loads((Path('/native-model')/'generation_config.json').read_text()).get('eos_token_id'))
        observe_method(trainer,'_generate_and_score_completions',result['rollouts'])
        observe_method(trainer,'training_step',result['training_calls'])
        result.update(stage='training',training_started_UTC=utc());publish();training_started=time.monotonic()
        try:
            restore_generation_profile=bind_generation_profile_from_pinned_source(scope['torch'],model,result)
            train_result=trainer.train()
        finally:
            synchronize_devices(torch);result.update(training_wall_seconds=time.monotonic()-training_started,training_closed_UTC=utc())
        if restore_generation_profile is not None:restore_generation_profile()
        result.update(actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,
            trainer_log_history=trainer.state.log_history,model_training_after=model.training,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            per_device_max_Torch_allocated_bytes={str(d):torch.cuda.max_memory_allocated(d) for d in range(3)},
            per_device_max_Torch_reserved_bytes={str(d):torch.cuda.max_memory_reserved(d) for d in range(3)},
            unknown_update_coverage_count=sum(x['genuine_effective_update'] is None for x in result['steps']),
            actual_optimizer_calls=len(result['steps']),actual_rollout_calls=len(result['rollouts']),
            useful_active_completion_tokens=sum(x['active_completion_tokens'] or 0 for x in result['loss_inputs']),
            actual_prompt_tokens=sum(x['prompt_tokens'] or 0 for x in result['loss_inputs']))
        assert trainer.state.global_step==SCREEN_STEPS and len(result['steps'])==SCREEN_STEPS
        assert result['computational_guard_scopes']['model_forward_calls']>0
        assert all(result['functional_boundary_guard']['counts'].get(label,0)>0 for label in ('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs'))
        assert result['verified_genuine_GRPO_updates']>=1 and result['steps'][-1]['parameter_audit_performed'] and result['steps'][-1]['finite_parameters']
        packed_audit(model,torch,native,result,'after_training',packed_control)
        assert result['gradient_audit']['LoRA_parameter_gradients'] and result['gradient_audit']['decoder_input_gradients'], 'Real LoRA and decoder-input gradient evidence missing'
        assert all(x['finite'] for key in ('LoRA_parameter_gradients','decoder_input_gradients') for x in result['gradient_audit'][key])
        assert all(any(x['L2']>0 for x in result['gradient_audit'][key]) for key in ('LoRA_parameter_gradients','decoder_input_gradients')), 'No nonzero actual gradient flow'
        checkpoint(model,trainer.optimizer,trainer.state,torch,np,'final',result,trainer.lr_scheduler);publish()
        # Detach the generation observer for the separately scoped after-probe.
        model.generate=original_generate
        heldout(scope,model,tokenizer,torch,result,'after')
        result.update(stage='complete',passed=True,
            scope='Two actual updates of original native31B W4A16 group32 checkpoint under original100-step schedule/G2 in separate32768-cap singleprocessCUDA-sharded GPU-checkpointing cohort on physicalGPUs0,1,5/logical0,1,2. Concurrent job timings are diagnostic, not isolated performance qualification. Actualoccupancy differs fromconfiguredcap; no600s/MFU/bandwidth/quality/convergence claim.',
            learning_curve='Actual per-step trainer logs,original reward components/variance,masked tokens and verified first/terminal deltas; completion alone does not prove convergence.')
    except BaseException as error:
        result.update(passed=False,error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-32768:])
        if trainer is not None:result['actual_global_step']=int(trainer.state.global_step)
        try:
            if model is not None and trainer is not None and not any(x['label']=='final' for x in result['checkpoints']):
                checkpoint(model,trainer.optimizer,trainer.state,scope['torch'],scope['np'],'final-partial',result,trainer.lr_scheduler)
        except BaseException as saved:result['partial_checkpoint_error']=type(saved).__name__+': '+str(saved)[:2048]
    finally:
        if restore_generation_profile is not None:restore_generation_profile()
        if restore_guards is not None:restore_guards()
        if restore_head is not None:restore_head()
        result.update(closed=True,closed_UTC=utc(),seconds=time.monotonic()-began,output_regular_file_bytes=output_size())
        publish()
    print(json.dumps(dict(passed=result['passed'],actual_global_step=result.get('actual_global_step'),
        verified_genuine_GRPO_updates=result['verified_genuine_GRPO_updates'],receipt=str(OUTPUT),seconds=result['seconds'])))
    return 0 if result['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"frameworks_GPU_Docker_calls":0,"model_dataset_loads":0}')
