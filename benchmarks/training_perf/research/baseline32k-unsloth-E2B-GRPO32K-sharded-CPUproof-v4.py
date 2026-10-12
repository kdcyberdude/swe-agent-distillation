"""CPU-only actual-source routes/bounds; synthetic facades, no GPU qualification."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace,ModuleType
import time

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v4.py'
PROOF=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v4.json'
PREP=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v4.json'


def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Device:
    def __init__(self,kind,index=None):self.type=kind;self.index=index
    def __str__(self):return self.type+(':'+str(self.index) if self.index is not None else '')
    def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)


def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={44} and not PROOF.exists() and not PREP.exists()
    worker=load(WORKER,'_sharded_source');base=load(H/'baseline32k-unsloth-GRPO-reference-worker-v3.py','_frozen_source')
    fakes=load(H/'baseline32k-unsloth-GRPO-reference-CPUproof-v3.py','_source_facades_only')
    code,changes=worker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes());original,_=base.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())
    inverse=code
    for change in reversed(changes[2:]):inverse=inverse.replace(change['after'],change['before'])
    assert inverse==original and len(changes)==5
    assert 'max_steps = 100' in code and 'loss_type = \'bnpo\'' in code and 'num_generations = 2' in code
    assert code.count('offload_layers = None')==2 and code.count('use_gradient_checkpointing = True')==2 and 'offload_embedding = False' in code
    tree=ast.parse(WORKER.read_text());oldtree=ast.parse((H/'baseline32k-unsloth-GRPO-reference-worker-v3.py').read_text())
    for name in ('bind_text_processor','checkpoint'):
        a=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        b=next(x for x in oldtree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        assert ast.dump(a)==ast.dump(b)
    assert worker.MAX_STEPS==100 and worker.SCREEN_STEPS==2 and worker.MAX_SECONDS==900
    # Execute actual gpu_setup against metadata-only fake APIs, never import Torch.
    fake=ModuleType('torch');fake.cuda=SimpleNamespace(device_count=lambda:2,
        get_device_properties=lambda d:SimpleNamespace(uuid=worker.UUIDS[d],name='CPU facade',major=8,minor=9),
        mem_get_info=lambda d:(24*2**30,24*2**30),can_device_access_peer=lambda i,j:True)
    saved_torch=sys.modules.get('torch');saved_env=os.environ.get('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS');os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']='1';sys.modules['torch']=fake
    try:planner,hardware=worker.gpu_setup()
    finally:
        if saved_torch is None:sys.modules.pop('torch',None)
        else:sys.modules['torch']=saved_torch
        if saved_env is None:os.environ.pop('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS',None)
        else:os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']=saved_env
    assert set(planner['max_memory'])==set(range(2)) and len(hardware['P2P_capability'])==2
    assert 'activation_reserve_bytes' not in planner and all(x==22*2**30 for x in planner['max_memory'].values())
    # Exact root-assigned four-CPU affinity contract, with no change to real preparation affinity.
    original_affinity=worker.os.sched_getaffinity;original_env=os.environ.get('BASELINE32K_EXPECTED_CPU_IDS')
    try:
        for cpus in ([4,5,6,7],[8,9,10,11]):
            os.environ['BASELINE32K_EXPECTED_CPU_IDS']=','.join(map(str,cpus));worker.os.sched_getaffinity=lambda _,cpus=cpus:set(cpus)
            assert worker.check_cpu_contract()==cpus
        for expected,actual in [('4,5,6,8',{4,5,6,7}),('4,5,6',{4,5,6}),('4,5,6,6',{4,5,6,7}),('23,24,25,26',{23,24,25,26})]:
            os.environ['BASELINE32K_EXPECTED_CPU_IDS']=expected;worker.os.sched_getaffinity=lambda _,actual=actual:actual
            try:worker.check_cpu_contract();raise RuntimeError('WrongCPU/count/pool admitted')
            except AssertionError:pass
    finally:
        worker.os.sched_getaffinity=original_affinity
        if original_env is None:os.environ.pop('BASELINE32K_EXPECTED_CPU_IDS',None)
        else:os.environ['BASELINE32K_EXPECTED_CPU_IDS']=original_env
    # Wrong GPU architecture must not pass setup (only metadata facades).
    original_get=fake.cuda.get_device_properties;fake.cuda.get_device_properties=lambda d:SimpleNamespace(uuid=worker.UUIDS[d],name='CPU facade',major=12,minor=0)
    sys.modules['torch']=fake;os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']='1'
    try:
        try:worker.gpu_setup();raise RuntimeError('SM120 in fixedSM89 allocation admitted')
        except AssertionError:pass
    finally:
        fake.cuda.get_device_properties=original_get
        if saved_torch is None:sys.modules.pop('torch',None)
        else:sys.modules['torch']=saved_torch
        if saved_env is None:os.environ.pop('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS',None)
        else:os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']=saved_env
    # Actual installed resolver with fake planner. It must receive CUDA-only budgets.
    loader=B/'unsloth-large-package-source-v1/unsloth/models/loader_utils.py';resolver=next(x for x in ast.parse(loader.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='resolve_unsloth_device_map')
    recorded=[];zoo=ModuleType('unsloth_zoo');zp=ModuleType('unsloth_zoo.device_map_planner')
    def plan(name,max_memory,**kwargs):
        recorded.append((max_memory,kwargs));return SimpleNamespace(device_map={'layer'+str(i):i for i in range(2)},describe=lambda:'CPU facade plan')
    zp.plan_device_map_for_pretrained=plan;prior={key:sys.modules.get(key) for key in ('unsloth_zoo','unsloth_zoo.device_map_planner')}
    sys.modules.update({'unsloth_zoo':zoo,'unsloth_zoo.device_map_planner':zp})
    scope=dict(torch=fake,_PLANNED_DEVICE_MAPS={'unsloth_balanced':'balanced','unsloth':'sequential'},UNSLOTH_DEVICE_MAP='unsloth',UNSLOTH_BALANCED_DEVICE_MAP='unsloth_balanced',DEVICE_TYPE_TORCH='cuda',is_distributed=lambda:False,_as_bytes=int)
    try:
        exec(compile(ast.Module(body=[resolver],type_ignores=[]),str(loader),'exec'),scope)
        with contextlib.redirect_stdout(io.StringIO()):mapping=scope['resolve_unsloth_device_map']('unsloth_balanced','readonly model',planner_kwargs=planner)
        assert set(mapping.values())==set(range(2)) and set(recorded[0][0])==set(range(2))
    finally:
        for key,value in prior.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    # Actual placement and optimizer guards, positive and negative paths.
    Tensor=fakes.Tensor
    def tensor(device,count=2):
        value=Tensor([1.,2.],count=count);value.device=device;value.requires_grad=True;value.data_ptr=lambda:123 if device.index==0 else device.index+200;return value
    parameters=[('layers.'+str(i)+'.lora_A',tensor(Device('cuda',i))) for i in range(2)]
    buffers=[('rotary.full_attention_inv_freq',tensor(Device('cpu'),128))]
    model=SimpleNamespace(hf_device_map={'layers.'+str(i):i for i in range(2)},
        named_parameters=lambda **kwargs:parameters,named_buffers=lambda **kwargs:buffers,
        named_modules=lambda:[('',model)],
        get_input_embeddings=lambda:SimpleNamespace(weight=parameters[0][1]),get_output_embeddings=lambda:SimpleNamespace(weight=parameters[0][1]))
    states={parameters[0][1]:{'state1':tensor(Device('cuda',0)), 'step':tensor(Device('cpu'),1)}}
    result={'placement_audits':[]};worker.placement_audit(model,SimpleNamespace(state=states),result,'CPU facade')
    for which in ('weight','buffer','map','optimizer'):
        prior=(parameters[0][1].device,list(buffers),dict(model.hf_device_map),dict(states[parameters[0][1]]))
        if which=='weight':parameters[0][1].device=Device('cpu')
        if which=='buffer':buffers.append(('saved_activation',tensor(Device('cpu'))))
        if which=='map':model.hf_device_map={'':0}
        if which=='optimizer':states[parameters[0][1]]['state1']=tensor(Device('cpu'))
        try:worker.placement_audit(model,SimpleNamespace(state=states),result,'negative');raise RuntimeError('NonCUDA '+which+' admitted')
        except AssertionError:pass
        parameters[0][1].device,buffers[:],model.hf_device_map,states[parameters[0][1]]=prior
    # Map metadata is optional, tensor residency remains authoritative; do not invent an hfmap.
    original_map=model.hf_device_map;model.hf_device_map=None
    worker.placement_audit(model,SimpleNamespace(state=states),result,'missingmap_twoCUDA')
    assert result['placement_audits'][-1]['passed'] and result['placement_audits'][-1]['hf_device_map'] is None
    child=SimpleNamespace(hf_device_map=original_map);model.named_modules=lambda:[('',model),('base_model.model',child)]
    worker.placement_audit(model,SimpleNamespace(state=states),result,'original_child_map_twoCUDA')
    assert result['placement_audits'][-1]['hf_device_map_owner']=='original owned attribute at base_model.model'
    model.named_modules=lambda:[('',model)];olddev=parameters[1][1].device;parameters[1][1].device=Device('cuda',0)
    try:worker.placement_audit(model,None,result,'missingmap_oneCUDA');raise RuntimeError('SingleGPU fallback admitted')
    except AssertionError:pass
    assert result['placement_audits'][-1]['passed'] is False and result['placement_audits'][-1]['actual_parameter_cuda_indices']==[0]
    assert len(result['placement_audits'][-1]['parameters'])==2
    parameters[1][1].device=olddev;model.hf_device_map=original_map
    # Execute actual TF5.8 dispatch conditional: single-device mapping legitimately skips dispatch.
    modeling=B/'unsloth103-placement-source-v1/transformers/modeling_utils.py'
    dispatch=next(x for x in ast.walk(ast.parse(modeling.read_text())) if isinstance(x,ast.If) and
        'len(set(device_map.values())) > 1' in ast.unparse(x.test) and any(isinstance(y,ast.Call) and isinstance(y.func,ast.Name) and y.func.id=='accelerate_dispatch' for y in ast.walk(x)))
    dispatchcode=compile(ast.Module(body=[dispatch],type_ignores=[]),str(modeling)+':actualdispatchconditional','exec');calls=[]
    scope=dict(model=object(),hf_quantizer=None,offload_folder=None,disk_offload_index=None,offload_buffers=False,
        accelerate_dispatch=lambda *a:calls.append(a),device_map={'':0})
    exec(dispatchcode,scope);assert len(calls)==0
    scope['device_map']={'layer0':0,'layer1':1};exec(dispatchcode,scope);assert len(calls)==1
    fake.autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=lambda pack,unpack:SimpleNamespace(pack=pack,unpack=unpack)))
    guarded={'saved_tensor_devices':{}};hooks=worker.activation_guard(fake,guarded)
    Tensor.is_floating_point=lambda self:True
    assert hooks.pack(tensor(Device('cuda',2))).device.type=='cuda'
    try:hooks.pack(tensor(Device('cpu')));raise RuntimeError('CPU saved floating activation admitted')
    except AssertionError:pass
    empty=tensor(Device('cpu'),0);assert hooks.pack(empty) is empty
    # Actual two-step callback with original100-step schedule, not2-step scheduler.
    runnode=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run');auditnode=next(x for x in ast.walk(runnode) if isinstance(x,ast.ClassDef) and x.name=='Audit')
    torch=fakes.Torch();r={'steps':[],'loss_inputs':[],'verified_genuine_GRPO_updates':0};param=parameters[0][1];param.grad=Tensor([.25,.5])
    names=dict(TrainerCallback=object,trainable={'lora_A':param},torch=torch,result=r,MAX_STEPS=100,SCREEN_STEPS=2,
        deadline=lambda:None,time=time,utc=worker.utc,publish=lambda:None,placement_audit=lambda *a,**k:None,model=model)
    exec(compile(ast.Module(body=[auditnode],type_ignores=[]),str(WORKER)+':actual Audit','exec'),names)
    audit=names['Audit']();args=SimpleNamespace(gradient_accumulation_steps=2);state=SimpleNamespace(global_step=0);control=SimpleNamespace(should_training_stop=False,should_save=True)
    for step in (1,2):
        r['loss_inputs'].extend([dict(coverage_known=True,finite_advantages=True,nonzero_advantages=True,active_completion_tokens=8)]*2)
        audit.on_step_begin(args,state,control);audit.on_pre_optimizer_step(args,state,control,optimizer=SimpleNamespace(param_groups=[dict(lr=0 if step==1 else 5e-6)]))
        if step==2:param.values=[v+.01 for v in param.values]
        audit.on_optimizer_step(args,state,control,optimizer=None);state.global_step=step;audit.on_step_end(args,state,control)
        assert control.should_training_stop==(step==2)
    assert r['verified_genuine_GRPO_updates']==1
    try:audit.on_step_begin(args,state,control);raise RuntimeError('Third update admitted')
    except AssertionError:pass
    # Actual TF5.8 decoder caller and attention callee, with passive observer installed.
    gemma=B/'unsloth-large-package-source-v1/transformers/models/gemma4/modeling_gemma4.py'
    classes={x.name:x for x in ast.parse(gemma.read_text()).body if isinstance(x,ast.ClassDef)}
    methods={}
    for classname in ('Gemma4TextAttention','Gemma4TextDecoderLayer'):
        node=copy.deepcopy(next(x for x in classes[classname].body if isinstance(x,ast.FunctionDef) and x.name=='forward'))
        node.returns=None
        for arg in node.args.args+node.args.kwonlyargs:arg.annotation=None
        if node.args.kwarg is not None:node.args.kwarg.annotation=None
        methods[classname]=node
    moved=[];registered=[]
    def move(self,device):
        moved.append((str(self.device),str(device)));value=tensor(device);value.shape=self.shape;return value
    Tensor.to=move;Tensor.transpose=lambda self,*a:self;Tensor.__add__=lambda self,other:self;Tensor.__mul__=lambda self,other:self
    query=tensor(Device('cuda',1));query.shape=(1,1,2)
    q_proj=lambda _:query;q_proj.weight=query
    source_scope=dict(apply_rotary_pos_emb=lambda q,*a,**k:q,
        eager_attention_forward=lambda self,q,k,v,*a,**kw:(q,None),
        ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda name,default:default))
    exec(compile(ast.Module(body=[methods['Gemma4TextAttention']],type_ignores=[]),str(gemma)+':actual attention.forward','exec'),source_scope)
    attention_forward=source_scope['forward']
    class Attention:
        is_kv_shared_layer=True;store_full_length_kv=False;layer_type='sliding_attention';layer_idx=15
        head_dim=2;attention_dropout=0.;training=True;scaling=1.;sliding_window=512
        config=SimpleNamespace(_attn_implementation='eager')
        def register_forward_pre_hook(self,callback,with_kwargs):registered.append(callback);return SimpleNamespace(remove=lambda:None)
        def __call__(self,**kwargs):
            for callback in registered:callback(self,(),kwargs)
            return attention_forward(self,**kwargs)
    attention=Attention();attention.q_proj=q_proj;attention.q_norm=lambda q:q;attention.o_proj=lambda x:x
    layer=SimpleNamespace(self_attn=attention,input_layernorm=lambda x:x,post_attention_layernorm=lambda x:x,
        pre_feedforward_layernorm=lambda x:x,mlp=lambda x:x,post_feedforward_layernorm=lambda x:x,
        enable_moe_block=False,hidden_size_per_layer_input=0,layer_scalar=1.)
    kv_result={'shared_kv_devices':[]}
    worker.install_kv_audit(SimpleNamespace(modules=lambda:[attention]),kv_result)
    cudaKV=tensor(Device('cuda',0));cudaKV.shape=(1,1,2)
    exec(compile(ast.Module(body=[methods['Gemma4TextDecoderLayer']],type_ignores=[]),str(gemma)+':actual decoder.forward','exec'),source_scope)
    returned=source_scope['forward'](layer,query,shared_kv_states={'sliding_attention':(cudaKV,cudaKV)},position_embeddings=(None,None),attention_mask=None)
    assert returned is query and moved==[('cuda:0','cuda:1'),('cuda:0','cuda:1')]
    assert len(kv_result['shared_kv_devices'])==1 and kv_result['shared_kv_devices'][0]['shared_layer_type']=='sliding_attention'
    for callback in registered:callback(attention,(),dict(shared_kv_states=None))
    assert len(kv_result['shared_kv_devices'])==1
    try:registered[0](attention,(),dict(shared_kv_states={'sliding_attention':(tensor(Device('cpu')),cudaKV)}));raise RuntimeError('CPU borrowed KV admitted')
    except AssertionError:pass
    # Installed source bytes/currentboot are actual retained evidence; version function is a CPU facade.
    gatepath=H/'baseline32k-unsloth103-runtime-gates-v1.json';gate=json.loads(gatepath.read_text())
    post=Path(gate['post_compat_export']['path']).parent;fresh=Path(gate['source_export']['path']).parent
    import importlib.metadata
    prior_version=importlib.metadata.version;prior_Path=worker.Path;bad=None
    class GatePath:
        def __init__(self,name):self.value=Path(name)
        def __truediv__(self,name):return GatePath(self.value/name)
        def is_absolute(self):return self.value.is_absolute()
        @property
        def parts(self):return self.value.parts
        def read_text(self):
            if str(self.value)=='/proc/sys/kernel/random/boot_id' and bad=='boot':return 'retained-old-boot'
            return self.value.read_text()
        def read_bytes(self):
            if str(self.value)=='/input/unsloth103-runtime-gates.json':return gatepath.read_bytes()
            relative=str(self.value).removeprefix('/env/venv/lib/python3.12/site-packages/')
            if bad=='source' and relative=='unsloth/models/vision.py':return b'wrongbytes'
            path=(post/relative) if (post/relative).is_file() else (fresh/relative)
            return path.read_bytes()
    worker.Path=GatePath
    importlib.metadata.version=lambda name:gate['installed_package_versions'][name]
    try:
        identity=worker.runtime_gate();assert identity['actual_versions']['transformers']=='5.8.0' and len(identity['actual_installed_sources'])==21
        for bad in ('source','boot','version'):
            importlib.metadata.version=(lambda name:'5.5.0' if name=='transformers' else gate['installed_package_versions'][name]) if bad=='version' else lambda name:gate['installed_package_versions'][name]
            try:worker.runtime_gate();raise RuntimeError('Bad fresh '+bad+' admitted')
            except AssertionError:pass
    finally:worker.Path=prior_Path;importlib.metadata.version=prior_version
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    proof=dict(passed=True,worker=ref(WORKER),protected_worker3=ref(H/'baseline32k-unsloth-GRPO-reference-worker-v3.py'),
        selected_official_inverse_exact=True,derived_edits=changes[2:],checkpoint_processor_AST_unchanged=True,
        actual_setup_and_installed_resolver_executed_with_facades=True,CUDA_only_budget_keys=list(range(2)),
        fixed_physical_GPU3_4_visible0_1_SM89_CPUfacade=True,wrongSM_rejected=True,root_queue_exactfourCPU_affinity_positive_and_wrongCPU_count_pool_negatives=True,
        actual_parameter_buffer_optimizer_placement_guards=True,balancedauto_no_hard_activationreserve=True,
        optional_original_hfmap_authoritative_tensor_inventory_twoCUDA=True,original_owned_wrapper_map_provenance=True,singleGPU_missingmap_rejected_with_inventory_retained=True,actual_TF58_singledevice_skips_dispatch_multidevice_calls=True,CPU_rotary_constant_and_optimizer_step_exceptions=True,
        CPUweight_buffer_map_optimizer_negatives_rejected=True,CPU_saved_nonempty_floating_activation_rejected=True,
        actual_two_step_callback_stop_original100scheduler=True,firstpositiveLR_genuine_delta_CPUfacade=True,thirdstep_rejected=True,
        whole_actual_TF58_decoder_and_attention_caller_source_CPUfacade=True,actual_new_sharedKV_observer_in_called_route=True,borrowedKV_cuda_to_cuda_route=moved,CPUborrowedKV_rejected=True,None_sharedstate_no_observer_events=True,
        actual103_gate_source_boot_versions_CPUfacade=True,fresh_source_wrongboot_TF55_version_negatives_rejected=True,
        realCUDApayloadroute_not_profiled=True,framework_GPU_model_tensor_DSO_Docker_calls=0,synthetic_facades_not_runtime_or_numerical_qualification=True,
        package_loader=ref(loader),pinned_Gemma4_source=ref(gemma),default_off=json.loads(default.stdout),seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    # Root creates a fresh103 controller/admission after the stockbaseline closes/readout.
    prep=json.loads((H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v3.json').read_text())
    prep.update(schema='baseline32k_unsloth_E2B_GRPO32K_sharded_PREP_v4',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        status='ACTUAL103_TF58_TWO_GPU_DIAGNOSTIC_CPU_SOURCE_PROVED_RUNTIME_HELD',source_sha256={},
        protected_v3=ref(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v3.py'),actual103_gate=ref(gatepath),
        full103_lock=ref(H/'baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt'),
        source_changes='Original selected program/LoRA/rewards/checkpoint/gradient/observers unchanged fromv3. Omit hard2GiB activationreserve to restore actual Unsloth balancedauto while measured max_memory free−2GiB/head0 remains. Record original map if exposed, preserve complete authoritative CUDA tensor inventory beforeguards, requirebothactualCUDAids; no injected map or CPUfallback.',
        cohort='Actual103/TF5.8/E2B BF16 originalmatrixrewards/r32alpha64/G2/BNPO/100schedule, callbackstop2, combined32768 cap and CUDAcheckpointingTrue. TwoGPU3,4 concurrentdiagnostic allocation; no comparable training-performance or quality result promoted.',
        TF58_sharedKV='Actual Gemma4TextDecoderLayer.forward calls attention with shared_kv_states[layer_type]; source preserves original .to(query_states.device). CPU facade proves caller/observer routing only, not physicalPCIeP2P or correct32Kcache semantics.',
        actual_model_or_32K_kernel_qualification=False)
    prep.update(GPU_UUID_order=worker.UUIDS,physical_GPU_indices=[3,4],inside_cuda_ordinals=[0,1],visible_GPUs=2,kind='diagnostic',
        concurrency_comparable_performance=False,execution='Singleprocess twoGPU CUDA model/layer placement; noDDP/FSDP2 or simultaneousGPUcompute claim',
        version_contract='Actual fresh103 versions/metadata and all21 postcompat sources from gate104fa7/currentboot; Transformers5.8, not original101/TF5.5 runtime. GPU import/SM/kernel/learning outcomes held.',
        measurements='Actual2callbacks/hostwall/generation/rollout/reward/learner/tokenmasks/firstgenuineupdate/tinyheldout/checkpointmetadata; synchronize only visible0,1. Concurrenttimes diagnostic, no isolatedspeedup/MFU/bandwidth promotion.')
    prep['runtime'].update(CPUs=None,permitted_CPU_pool=list(range(26)),CPU_threads=4,preferred_CPUs=[4,5,6,7],
        CPU_assignment_contract='Exact rootqueue launch.json cpus==Docker cpuset==BASELINE32K_EXPECTED_CPU_IDS==actualaffinity, fourdistinctids0..25',
        proposed_consumer_seconds=900,proposed_parent_seconds=980,proposed_queue_seconds=1000)
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_E2B_SHARDED_V3_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_E2B_SHARDED_V4_ROOT_ALLOWED='1',BASELINE32K_EXPECTED_CPU_IDS='<ROOT_ACTUAL_QUEUE_CPU_ASSIGNMENT>',NVIDIA_VISIBLE_DEVICES=','.join(worker.UUIDS),CUDA_VISIBLE_DEVICES=','.join(worker.UUIDS),HF_HOME='/env/receipts/E2B-sharded-v4-cache/hf',
        TRITON_CACHE_DIR='/env/receipts/E2B-sharded-v4-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/E2B-sharded-v4-cache/inductor')

    prep['runtime']['consumer_command_template']=['/env/venv/bin/python','-B','/input/worker.py','--inside']
    prep['held_runtime_gates']=['Root gracefulclosure/terminalowner proof releases oldexclusive reservation; retain allstockbaselinepartial/checkpoint evidence. No reuse of old authority.',
        'Freshrootcurrentboot/keeperexpiry/currentowners/globalSH+twoUUIDexclusiveleases/source/modelstat/disk/RAM/cachecapacity andpermissions; newcontroller+AP, noexpiredv1/env3reuse',
        'Inside exact actual103gate/installmetadata/postcompat source hashes/currentboot check; realframework imports/SM89+SM120/modelkernel behavior first-screen outcomes',
        'Actual plannermust return/load originalparameters/tiedhead/LoRA across visible0,1CUDA; noCPUweight/activation offload or hostrelay fallback',
        'Actual TF5.8/Unsloth sharedKV/cache/GPUcheckpoint hooks plus finitelearner/optimizerdelta and>=1genuinepositiveLR/nonzeroGRPO update in2callbacks',
        'Actual2step/rolloutcounts/32Kcombinedcap/EOS-inclusive lengths andretained masks; no100configurednumerator/forcedpadding/context-saturation assumption',
        'Concurrent diagnostic jobs may shareCPU/RAM/storage/PCIe/thermal resources; no comparable performance promotion from their timings',
        'Actualsustained600s usefulMFU/physicalHBM/P2Pbandwidth/boardenergy/full32Kcachequality/time-to-equivalent-quality andbroaderconvergence remainunknown']
    prep.update(retained_failure=ref(H/'baseline32k-unsloth-E2B-parallel-readout-v3.json'),
        planner_activation_reserve='Omitted -> default balancedauto computes per-deviceactivation slack; stillmeasured max_memory<=free−2GiB. CPU source/metadata proof, actual placement/activation/KV/learner peak fit remains held.',
        map_authority='Original hfmap optional metadata; actual namedparameters/buffers/optimizer tensors and tiedhead determine residency. BothactualCUDAids required; failedguard retains inventory. No modelattribute or hook mutation.',
        actual_multidevice_after_load_qualification=False)
    sources=[modeling,B/'unsloth103-placement-source-v1/manifest.json',B/'unsloth103-placement-source-v1/peft/peft_model.py',H/'baseline32k-unsloth-E2B-parallel-readout-v3.json',H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v3.py',H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v3.json',WORKER,PROOF,Path(__file__).resolve(),H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v1.py',H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v1.json',
        H/'baseline32k-unsloth-GRPO-reference-worker-v3.py',H/'baseline32k-unsloth-GRPO-reference-CPUproof-v3.py',H/'baseline32k-unsloth-GRPO-official-v1.py',
        H/'baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt',H/'baseline32k-unsloth-GRPO32K-observer-contract-v1.json',gatepath]
    for key in ('installation_receipt','source_export','post_compat_export','compatibility_receipt'):sources.append(Path(gate[key]['path']))
    for name,digest in gate['installed_source_sha256'].items():
        path=(post/name) if (post/name).is_file() else (fresh/name)
        assert ref(path)['sha256']==digest;sources.append(path)
    sidecar=H/'baseline32k-unsloth-E2B-sidecars-v1.json';sources.append(sidecar)
    for item in json.loads(sidecar.read_text())['actual_sidecars']:sources.append(H/'baseline32k-unsloth-E2B-official-sidecars-v1'/item['filename'])
    prep['source_sha256']={str(x):ref(x)['sha256'] for x in sources}
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
