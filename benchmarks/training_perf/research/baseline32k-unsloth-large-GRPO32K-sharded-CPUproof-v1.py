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
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v1.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v1.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v1.json'


def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Device:
    def __init__(self,kind,index=None):self.type=kind;self.index=index
    def __str__(self):return self.type+(':'+str(self.index) if self.index is not None else '')
    def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)


def main():
    began=time.monotonic();assert not PREP.exists()
    retained_failures=json.loads(PROOF.read_text()).get('retained_preflight_failures',[]) if PROOF.exists() else []
    worker=load(WORKER,'_sharded_source');base=load(H/'baseline32k-unsloth-GRPO-reference-worker-v3.py','_frozen_source')
    fakes=load(H/'baseline32k-unsloth-GRPO-reference-CPUproof-v3.py','_source_facades_only')
    code,changes=worker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes());original,_=base.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())
    inverse=code
    for change in reversed(changes[2:]):inverse=inverse.replace(change['after'],change['before'])
    inverse=inverse.replace('/native-model','/output/work/model')
    assert inverse==original and len(changes)==6
    assert 'max_steps = 100' in code and 'loss_type = \'bnpo\'' in code and 'num_generations = 2' in code
    assert code.count('offload_layers = None')==2 and code.count('use_gradient_checkpointing = True')==2 and 'offload_embedding = False' in code
    tree=ast.parse(WORKER.read_text());oldtree=ast.parse((H/'baseline32k-unsloth-GRPO-reference-worker-v3.py').read_text())
    for name in ('bind_text_processor','checkpoint'):
        a=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        b=next(x for x in oldtree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        if name=='checkpoint':
            text=ast.get_source_segment(WORKER.read_text(),a).replace('<=MAX_FILE_RLIMIT','<=384*2**20').replace('    from unsloth.models.compressed_tensors_int4 import adapter_only_state_dict\n    with adapter_only_state_dict():adapter=','    adapter=')
            a=ast.parse(text).body[0]
        assert ast.dump(a)==ast.dump(b)
    assert worker.MAX_STEPS==100 and worker.SCREEN_STEPS==2 and worker.MAX_SECONDS==900
    # Execute actual gpu_setup against metadata-only fake APIs, never import Torch.
    fake=ModuleType('torch');fake.cuda=SimpleNamespace(device_count=lambda:6,
        get_device_properties=lambda d:SimpleNamespace(uuid=worker.UUIDS[d],name='CPU facade',major=12,minor=0),
        mem_get_info=lambda d:(24*2**30,24*2**30),can_device_access_peer=lambda i,j:True)
    saved_torch=sys.modules.get('torch');saved_env=os.environ.get('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS');os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']='1';sys.modules['torch']=fake
    try:planner,hardware=worker.gpu_setup()
    finally:
        if saved_torch is None:sys.modules.pop('torch',None)
        else:sys.modules['torch']=saved_torch
        if saved_env is None:os.environ.pop('UNSLOTH_PLACE_NO_PLACEMENT_PARAMS',None)
        else:os.environ['UNSLOTH_PLACE_NO_PLACEMENT_PARAMS']=saved_env
    assert set(planner['max_memory'])==set(range(6)) and len(hardware['P2P_capability'])==30
    # Actual installed resolver with fake planner. It must receive CUDA-only budgets.
    loader=B/'unsloth-large-package-source-v1/unsloth/models/loader_utils.py';resolver=next(x for x in ast.parse(loader.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='resolve_unsloth_device_map')
    recorded=[];zoo=ModuleType('unsloth_zoo');zp=ModuleType('unsloth_zoo.device_map_planner')
    def plan(name,max_memory,**kwargs):
        recorded.append((max_memory,kwargs));return SimpleNamespace(device_map={'layer'+str(i):i for i in range(6)},describe=lambda:'CPU facade plan')
    zp.plan_device_map_for_pretrained=plan;prior={key:sys.modules.get(key) for key in ('unsloth_zoo','unsloth_zoo.device_map_planner')}
    sys.modules.update({'unsloth_zoo':zoo,'unsloth_zoo.device_map_planner':zp})
    scope=dict(torch=fake,_PLANNED_DEVICE_MAPS={'unsloth_balanced':'balanced','unsloth':'sequential'},UNSLOTH_DEVICE_MAP='unsloth',UNSLOTH_BALANCED_DEVICE_MAP='unsloth_balanced',DEVICE_TYPE_TORCH='cuda',is_distributed=lambda:False,_as_bytes=int)
    try:
        exec(compile(ast.Module(body=[resolver],type_ignores=[]),str(loader),'exec'),scope)
        with contextlib.redirect_stdout(io.StringIO()):mapping=scope['resolve_unsloth_device_map']('unsloth_balanced','readonly model',planner_kwargs=planner)
        assert set(mapping.values())==set(range(6)) and set(recorded[0][0])==set(range(6))
    finally:
        for key,value in prior.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    # Actual placement and optimizer guards, positive and negative paths.
    Tensor=fakes.Tensor
    Tensor.is_floating_point=lambda self:True
    def tensor(device,count=2):
        value=Tensor([1.,2.],count=count);value.device=device;value.requires_grad=True;value.data_ptr=lambda:123 if device.index==0 else device.index+200;return value
    parameters=[('layers.'+str(i)+'.lora_A',tensor(Device('cuda',i))) for i in range(6)]
    buffers=[('rotary.full_attention_inv_freq',tensor(Device('cpu'),128))]
    model=SimpleNamespace(hf_device_map={'layers.'+str(i):i for i in range(6)},
        named_parameters=lambda **kwargs:parameters,named_buffers=lambda **kwargs:buffers,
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
    # Native header/sidecars are retained text/stat only, never tensor payload.
    metadata_path=B/'unsloth-large-QAT-model-metadata-v2/manifest.json'
    header_path=metadata_path.parent/'model.safetensors.header.json'
    native=json.loads(metadata_path.read_text());native_root=Path(native['model_dir'])
    config,modules=worker.native_metadata(native,native_root,header_path.read_bytes())
    assert len(modules)==410 and config['eos_token_id']==[1,106]
    for key in ('header','stat'):
        bad=copy.deepcopy(native)
        if key=='header':bad['weight']['header_sha256']='0'*64
        else:bad['weight']['stat'][2]+=1
        try:worker.native_metadata(bad,native_root,header_path.read_bytes());raise RuntimeError('Bad native '+key+' identity admitted')
        except AssertionError:pass
    # Fresh-runtime binding is tested with synthetic source bytes/version values only.
    class Bytes:
        def __init__(self,name):self.name=name
        def read_bytes(self):return self.name.encode()
    class Site:
        def __truediv__(self,name):return Bytes(name)
    gate=dict(schema='baseline32k_unsloth_large_runtime_gate_v1',passed_CPU_install_dependencies=True,
        package_count=103,full_lock_sha256=worker.FULL_LOCK_SHA,
        installed_source_sha256={name:hashlib.sha256(name.encode()).hexdigest() for name in worker.RUNTIME_SOURCES},
        install_receipt=dict(inside_path='installfixture',sha256=hashlib.sha256(b'installfixture').hexdigest()),
        source_export=dict(inside_path='sourcefixture',sha256=hashlib.sha256(b'sourcefixture').hexdigest()))
    original_path=worker.Path;worker.Path=Bytes
    try:
        worker.runtime_gate(gate,Site(),lambda name:worker.EXPECTED_VERSIONS[name])
        for key in ('passed_CPU_install_dependencies','full_lock_sha256','source','version'):
            bad=copy.deepcopy(gate)
            if key=='passed_CPU_install_dependencies':bad[key]=False
            if key=='full_lock_sha256':bad[key]='0'*64
            if key=='source':bad['installed_source_sha256'][worker.RUNTIME_SOURCES[0]]='0'*64
            version=(lambda name:'5.5.0' if name=='transformers' else worker.EXPECTED_VERSIONS[name]) if key=='version' else lambda name:worker.EXPECTED_VERSIONS[name]
            try:worker.runtime_gate(bad,Site(),version);raise RuntimeError('Bad runtime '+key+' gate admitted')
            except AssertionError:pass
    finally:worker.Path=original_path
    # Execute actual Int4PackedLinear and Int4QuantState source classes against facades.
    packed_source=B/'unsloth-large-package-source-v1/unsloth/models/compressed_tensors_int4.py'
    kernel_source=B/'unsloth-large-package-source-v1/unsloth/kernels/int4_packed.py'
    class Linear:pass
    pt=fakes.Torch();pt.nn=SimpleNamespace(Linear=Linear);pt.bfloat16='torch.bfloat16';pt.int32='torch.int32';pt.Size=tuple
    pt.autograd=SimpleNamespace(Function=object)
    scope=dict(torch=pt,nn=pt.nn,__name__='unsloth.models.compressed_tensors_int4',__package__='unsloth.models')
    quant_class=next(x for x in ast.parse(kernel_source.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='Int4QuantState')
    exec(compile(ast.Module(body=[quant_class],type_ignores=[]),str(kernel_source)+':actual quantstate','exec'),scope)
    classes=[x for x in ast.parse(packed_source.read_text()).body if isinstance(x,ast.ClassDef) and x.name in ('_Int4LinearFunction','Int4PackedLinear')]
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(packed_source)+':actual packed classes','exec'),scope)
    Int4PackedLinear=scope['Int4PackedLinear'];Int4QuantState=scope['Int4QuantState']
    packed_package=ModuleType('unsloth.models.compressed_tensors_int4');packed_package.Int4PackedLinear=Int4PackedLinear
    kernel_package=ModuleType('unsloth.kernels.int4_packed');kernel_package.Int4QuantState=Int4QuantState
    calls=[]
    def input_vjp(grad,packed,qs):calls.append((grad,packed,qs));return Tensor([2.,4.])
    kernel_package.int4_matmul_t=input_vjp
    prior={key:sys.modules.get(key) for key in ('unsloth.models.compressed_tensors_int4','unsloth.kernels.int4_packed')}
    sys.modules.update({'unsloth.models.compressed_tensors_int4':packed_package,'unsloth.kernels.int4_packed':kernel_package})
    try:
        packed=[]
        for item in modules:
            module=Int4PackedLinear();module._parameters={};module._int4_bits=4;module._int4_group_size=32
            module._int4_dtype=pt.bfloat16;module._int4_layout=None;module.training=True
            module.out_features=item['weights']['weight_scale']['shape'][0];module.in_features=item['weights']['weight_packed']['shape'][1]*8
            for suffix,desc in item['weights'].items():
                value=tensor(Device('cuda',len(packed)%6));value.shape=tuple(desc['shape']);value.dtype=desc['dtype'];value.requires_grad=False;value._version=0
                module._parameters[suffix]=value
            module.parameters=lambda module=module:list(module._parameters.values())
            packed.append((item['name'],module))
        native['quantized_modules']=modules
        model=SimpleNamespace(named_modules=lambda:packed)
        class ConfigPath:
            def __init__(self,*a):pass
            def __truediv__(self,name):return self
            def read_text(self):return json.dumps(config)
        worker.Path=ConfigPath;actual={}
        baseline=worker.packed_audit(model,pt,native,actual,'fixture')
        worker.packed_audit(model,pt,native,actual,'same',baseline)
        first=packed[0][1]
        for key in ('CPUscale','bits','changed_frozen','NF4','dense'):
            restore=(first._parameters['weight_scale'].device,first.quant_state.bits,first._parameters['weight_scale']._version,list(packed))
            if key=='CPUscale':first._parameters['weight_scale'].device=Device('cpu')
            if key=='bits':first.quant_state.bits=8
            if key=='changed_frozen':first._parameters['weight_scale']._version+=1
            if key=='NF4':packed.append(('NF4',type('Linear4bit',(Linear,),{})()))
            if key=='dense':packed.append(('model.language_model.layers.0.unqualified',Linear()))
            try:worker.packed_audit(model,pt,native,actual,'negative',baseline);raise RuntimeError('Packed '+key+' fallback admitted')
            except AssertionError:pass
            first._parameters['weight_scale'].device,first.quant_state.bits,first._parameters['weight_scale']._version,packed[:]=restore
        Tensor.to=lambda self,*a,**k:self
        ctx=SimpleNamespace(saved_tensors=(first.weight,),needs_input_grad=(True,False,False,False),module=first,x_dtype=pt.bfloat16)
        grad=scope['_Int4LinearFunction'].backward(ctx,Tensor([1.,1.]))
        assert grad[0].values==[2.,4.] and grad[1:]==(None,None,None) and len(calls)==1
    finally:
        worker.Path=original_path
        for key,value in prior.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    # Actual passive hooks are installed/called through their registered facade routes.
    Tensor.norm=lambda self:sum(x*x for x in self.values)**.5
    registered={};prehooks={}
    def register(self,callback):registered.setdefault(id(self),[]).append(callback);return SimpleNamespace(remove=lambda:None)
    Tensor.register_hook=register
    params=[];layers=[]
    for device in range(6):
        value=tensor(Device('cuda',device));params.append(('model.language_model.layers.'+str(device)+'.q_proj.lora_B.default.weight',value))
        module=type('Gemma4TextDecoderLayer',(),{})();module.parameters=lambda value=value:[value]
        module.register_forward_pre_hook=lambda callback,with_kwargs,device=device:prehooks.setdefault(device,callback) or SimpleNamespace(remove=lambda:None)
        layers.append(('model.language_model.layers.'+str(device),module))
    result={};gm=SimpleNamespace(named_parameters=lambda:params,named_modules=lambda:layers)
    worker.install_gradient_audit(gm,pt,result)
    for device,(_,module) in enumerate(layers):
        value=tensor(Device('cuda',device));prehooks[device](module,(value,),{})
        for callback in registered[id(value)]:assert callback(value) is value
    for _,value in params:
        for callback in registered[id(value)]:assert callback(value) is value
    assert len(result['gradient_audit']['decoder_input_gradients'])==len(result['gradient_audit']['LoRA_parameter_gradients'])==6
    try:registered[id(params[0][1])][0](tensor(Device('cpu')));raise RuntimeError('CPU gradient admitted')
    except AssertionError:pass
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    proof=dict(passed=True,retained_preflight_failures=retained_failures,worker=ref(WORKER),selected_original_cell_inverse_exact=True,derived_edits=changes[2:],
        original_matrix_rewards_G2_rank32_alpha64_100schedule_preserved=True,actual_two_step_callback_stop_original100scheduler=True,
        actual_setup_fresh103_resolver_CPU_facade=True,fresh103_GPU_resolver_and_TF58_routes_held=True,
        original_native_header_410_INT4_BF16_scale_inventory=True,native_sidecar_and_stat_header_negatives_rejected=True,
        actual_packed_and_quantstate_source_classes_CPU_facade=True,actual_packed_backward_input_VJP_route_CPU_facade=True,
        CPUscale_NF4_dense_fallback_bits_frozen_mutation_negatives_rejected=True,
        actual_LoRA_parameter_and_decoder_input_registered_gradient_hooks_CPU_facade=True,CPUgradient_rejected=True,
        actual_placement_optimizer_and_saved_activation_guards_CPU_facade=True,
        adapter_only_state_dict_context_and_ordinary_checkpoint_contract_source_checked=True,
        fresh_runtime_lock_versions_installed_source_binding_negatives_rejected=True,
        default_off=json.loads(default.stdout),framework_GPU_model_tensor_DSO_Docker_calls=0,
        synthetic_facades_not_runtime_or_numerical_qualification=True,new_installed_source_export=ref(B/'unsloth-large-package-source-v1/manifest.json'),
        inputs=[ref(metadata_path),ref(header_path),ref(packed_source),ref(kernel_source)],seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    e2b_prep=json.loads((H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v1.json').read_text())
    env=e2b_prep['runtime']['environment'].copy();env.pop('BASELINE32K_UNSLOTH_E2B_SHARDED_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_ROOT_ALLOWED='1',UNSLOTH_COMPRESSED_TENSORS_INT4='packed',
        HF_HOME='/env/receipts/large-sharded-v1-cache/hf',TRITON_CACHE_DIR='/env/receipts/large-sharded-v1-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v1-cache/inductor')
    plan=H/'baseline32k-unsloth-large-baseline-adaptation-plan-v1.json'
    full_lock=H/'baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt'
    sources=[B/'unsloth-large-package-source-v1/manifest.json',WORKER,PROOF,Path(__file__).resolve(),H/'baseline32k-unsloth-GRPO-official-v1.py',H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v1.py',
        H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v1.json',H/'baseline32k-unsloth-GRPO-reference-worker-v3.py',H/'baseline32k-unsloth-GRPO-reference-CPUproof-v3.py',
        H/'baseline32k-unsloth-GRPO32K-observer-contract-v1.json',plan,full_lock,metadata_path,header_path,loader,packed_source,kernel_source]
    assert ref(full_lock)['sha256']==worker.FULL_LOCK_SHA
    gate_template=dict(schema='baseline32k_unsloth_large_runtime_gate_v1',passed_CPU_install_dependencies=None,package_count=103,
        full_lock_sha256=worker.FULL_LOCK_SHA,native_metadata_sha256=ref(metadata_path)['sha256'],
        installed_source_sha256={name:None for name in worker.RUNTIME_SOURCES},
        install_receipt=dict(inside_path='/input/install-receipt.json',sha256=None),source_export=dict(inside_path='/input/source-export.json',sha256=None),
        scope='Template only; root issues values from actual fresh103 CPU installation/dependency/source receipts. No GPU import/loading/kernel/gradient success prerequisite.')
    prep=dict(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v1',default_off=True,dispatch_allowed=False,
        status='CPU_SOURCE_PROVED_RUNTIME_HELD',worker=ref(WORKER),CPU_source_proof=ref(PROOF),source_sha256={str(x):ref(x)['sha256'] for x in sources},
        parent_packet=ref(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v1.py'),large_plan=ref(plan),full103_lock=ref(full_lock),
        new_environment_versions=worker.EXPECTED_VERSIONS,new_environment_installed_source_export=ref(B/'unsloth-large-package-source-v1/manifest.json'),new_environment_GPU_import_qualification=None,
        cohort='Original native31B W4A16 symmetricINT4/group32 checkpoint, originalmetadata/scales/EOS; BF16activation, rank32alpha64/G2/originalmatrixrewards/BNPO/100schedule; two-step32768-cap CUDAsharding+checkpointTrue derived cohort.',
        hardware='All six current canonical UUIDs visible/reserved; singleprocessCUDA model/layer placement, not DDP/FSDP2 or proof of simultaneous six-card compute.',
        GPU_UUID_order=worker.UUIDS,GPU6_excluded=True,combined_context_cap=32768,artificial_padding=False,actual_context_histogram=None,
        original_max_steps=100,callback_stop_after_actual_steps=2,LoRA_rank=32,LoRA_alpha=64,
        quantized_modules_from_actual_header=410,load_in_4bit=True,load_in_8bit=False,fast_inference=False,CPU_activation_offload_admitted=False,
        packed_contract='Exact actual Int4PackedLinear/Int4QuantState/module/header inventory and BF16scale shape/dtype, frozenbase/scales. Existing lossless kernel-layout repack/per-use temporary CUDAdecode allowed. Persistent dense/NF4/requantized fallback fails.',
        gradient_contract='Actual genuine optimizer delta plus bounded actual LoRA-B parameter and decoder-input tensor gradient hooks. Finite/nonzero-flow evidence; no numerical-VJP or all-layer/all-GPU coverage claim.',
        checkpoint_contract='Source-backed adapter_only_state_dict extraction suppresses full packed-base unpack; standardlosslessPEFT adapter plusoptimizer/scheduler/trainer/RNG. Initialhash/seed/RNG control only; no fullmodel or exactmidstepresume.',
        runtime_gate_template=gate_template,runtime=dict(environment=env,working_directory='/output/work',inside_receipt='/output/reference.json',CPUs=[0,1,2,3],
            host_RAM_limit_GiB=48,worker_seconds=900,proposed_consumer_seconds=900,proposed_parent_seconds=1020,proposed_queue_seconds=1080,
            root_final_budget_decision_required=True,persistent_output_limit_bytes=worker.MAX_OUTPUT,per_file_tensor_payload_limit_bytes=worker.MAX_FILE_PAYLOAD,
            proposed_per_file_RLIMIT_bytes=worker.MAX_FILE_RLIMIT,compilecache_proposed_limit_GiB=2,
            read_only_inputs=[dict(host_path=str(native_root),inside_path='/native-model'),dict(host_path=str(H/'baseline32k-unsloth-GRPO-official-v1.py'),inside_path='/input/official-GRPO.py'),
                dict(host_path=str(metadata_path),inside_path='/input/native-QAT-metadata.json'),dict(host_path=str(header_path),inside_path='/input/native-QAT-header.json')],
            required_fresh_inputs=['/input/large-runtime-gates.json','/input/install-receipt.json','/input/source-export.json']),
        observations='Actual two-step/rollout/reward/learner wall intervals, original rewardvariance/learning logs, EOS-inclusive existingTRLCPUlist lengths distinct from paddedslots and learnerreuse, perdeviceTorchpeaks, actual finalserializedbytes. No configured100 numerator, no32K-saturation assumption.',
        MFU=None,HBM_bandwidth=None,qualified_PCIe_bandwidth=None,board_energy=None,speedup_or_broad_quality_qualified=False,
        metadata_exceptions=['Source-backed tiny CPUrotary invfreq','Original packed weight_shape integer[2] metadata, not weights/scales','OptimizerCPUstep scalar','Empty/nonfloating savedtensor metadata','Explicit checkpoint/parameter-delta D2H diagnostics and original NumPy reward objective'],
        held_runtime_gates=['Stock interrupted60/100 reference retained; no finalweights or completed100-rate claim. Root reconciles terminal ownership and chooses honest baseline resumption/cohort.',
            'Fresh postreboot boot/owners/all7leases/modelstat/inputhashes/disk/RAM/tmpfs/cache/headroom and separately issued root admission/controller/permissions proof',
            'Actual new full103 installation/dependency/source receipts; CPU import/interface proof separately scoped; no old101 environment or installedsourcehash reuse',
            'Actual GPUframework/import/SM89+SM120 packed kernels/load/device-map/tiedhead and30directedpeer capability checks are first-screen outcomes',
            'Actual original410packedmodules/noNF4/no persistentdense fallback/frozenbaseBF16scales and realfinite LoRA/input-gradient/genuineoptimizer delta',
            'Actual CUDA-only parameter/optimizer/savedactivation placement; metadata-onlyexceptions; direct-transfer payload traffic remains unprofiled',
            'Actual attention/logprob/32K-length cache/learner fit, source joins and capacity remain unknown; no quadraticfallback assumption or full-context FLOP claim',
            'Actual2 rates/occupancy/checkpoint bytes qualify onlyfunctional observercohort; later600s sustained MFU/bandwidth and broader convergence held'],
        preparation=dict(CPU=44,max_RAM_GiB=2,framework_GPU_model_payload_DSO_Docker_env_network_AP_Git_calls=0))
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
