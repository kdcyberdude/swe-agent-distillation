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
WORKER=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v1.py'
PROOF=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v1.json'
PREP=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v1.json'


def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Device:
    def __init__(self,kind,index=None):self.type=kind;self.index=index
    def __str__(self):return self.type+(':'+str(self.index) if self.index is not None else '')
    def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)


def main():
    began=time.monotonic();assert not PROOF.exists() and not PREP.exists()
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
    loader=B/'unsloth-reference-package-source-v4/unsloth/models/loader_utils.py';resolver=next(x for x in ast.parse(loader.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='resolve_unsloth_device_map')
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
    # Whole pinned Gemma4Attention.forward executes borrowedCUDA KV transfers with metadata facades.
    gemma=B/'unsloth-reference-package-source-v4-placement/transformers/models/gemma4/modeling_gemma4.py';cls=next(x for x in ast.parse(gemma.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='Gemma4TextAttention');forward=copy.deepcopy(next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward'))
    forward.returns=None
    for arg in forward.args.args:arg.annotation=None
    forward.args.kwarg.annotation=None
    moved=[]
    def move(self,device):
        moved.append((str(self.device),str(device)));value=tensor(device);value.shape=self.shape;return value
    Tensor.to=move;Tensor.transpose=lambda self,*a:self
    query=tensor(Device('cuda',3));query.shape=(1,1,2)
    attention=SimpleNamespace(head_dim=2,q_proj=lambda _:query,q_norm=lambda q:q,is_kv_shared_layer=True,kv_shared_layer_index=9,store_full_length_kv=False,
        layer_idx=15,config=SimpleNamespace(_attn_implementation='eager'),attention_dropout=0.,training=True,scaling=1.,sliding_window=512,o_proj=lambda x:x)
    cudaKV=tensor(Device('cuda',0));cudaKV.shape=(1,1,2)
    ns=dict(apply_rotary_pos_emb=lambda q,*a,**k:q,eager_attention_forward=lambda self,q,k,v,*a,**kw:(q,None))
    exec(compile(ast.Module(body=[forward],type_ignores=[]),str(gemma)+':actual forward','exec'),ns)
    ns['forward'](attention,query,(None,None),None,SimpleNamespace(shared_layers={9:(cudaKV,cudaKV)}))
    assert moved==[('cuda:0','cuda:3'),('cuda:0','cuda:3')]
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    proof=dict(passed=True,worker=ref(WORKER),protected_worker3=ref(H/'baseline32k-unsloth-GRPO-reference-worker-v3.py'),
        selected_official_inverse_exact=True,derived_edits=changes[2:],checkpoint_processor_AST_unchanged=True,
        actual_setup_and_installed_resolver_executed_with_facades=True,CUDA_only_budget_keys=list(range(6)),
        actual_parameter_buffer_optimizer_placement_guards=True,CPU_rotary_constant_and_optimizer_step_exceptions=True,
        CPUweight_buffer_map_optimizer_negatives_rejected=True,CPU_saved_nonempty_floating_activation_rejected=True,
        actual_two_step_callback_stop_original100scheduler=True,firstpositiveLR_genuine_delta_CPUfacade=True,thirdstep_rejected=True,
        whole_actual_Gemma4Attention_forward_CPUfacade=True,borrowedKV_cuda_to_cuda_route=moved,
        realCUDApayloadroute_not_profiled=True,retained_CPU_preflight_failure=dict(source_sha256='b03fdfb1af4aa3bbfbcf58f24e24ed69bd71ae9d40177ba1a29ff7a4b67dd748',error='StopIteration: CPUproof class lookup usedGemma4Attention; exactclass isGemma4TextAttention. Proof-only lookup corrected.'),framework_GPU_model_tensor_DSO_Docker_calls=0,synthetic_facades_not_runtime_or_numerical_qualification=True,
        package_loader=ref(loader),pinned_Gemma4_source=ref(gemma),default_off=json.loads(default.stdout),seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    # Compact actionable packet; root creates new controller/AP only after stock100 closes.
    baseprep=json.loads((H/'baseline32k-unsloth-GRPO-reference-PREP-v3.json').read_text())
    sources=[WORKER,PROOF,Path(__file__).resolve(),H/'baseline32k-unsloth-GRPO-official-v1.py',H/'baseline32k-unsloth-GRPO-reference-worker-v3.py',H/'baseline32k-unsloth-isolated-lock-v3.requirements.lock.txt',loader,gemma,
        B/'unsloth-reference-package-source-v4/unsloth/models/vision.py',B/'unsloth-reference-package-source-v4-placement/manifest.json',B/'unsloth-reference-package-source-v4-placement/unsloth_zoo/device_map_planner.py',
        H/'baseline32k-unsloth-GRPO32K-observer-contract-v1.json']
    env=baseprep['root_only_runtime']['environment'].copy();env.pop('BASELINE32K_UNSLOTH_GRPO_REFERENCE_ROOT_ALLOWED');env.update(NVIDIA_VISIBLE_DEVICES=','.join(worker.UUIDS),CUDA_VISIBLE_DEVICES=','.join(worker.UUIDS),BASELINE32K_UNSLOTH_E2B_SHARDED_ROOT_ALLOWED='1',UNSLOTH_PLACE_NO_PLACEMENT_PARAMS='1',HF_HOME='/env/receipts/E2B-sharded-v1-cache/hf',TRITON_CACHE_DIR='/env/receipts/E2B-sharded-v1-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/E2B-sharded-v1-cache/inductor')
    prep=dict(schema='baseline32k_unsloth_E2B_GRPO32K_sharded_PREP_v1',default_off=True,dispatch_allowed=False,status='CPU_PROVED_PENDING_ROOT_REVIEW_AND_RUNTIME',
        worker=ref(WORKER),CPU_source_proof=ref(PROOF),source_sha256={str(x):ref(x)['sha256'] for x in sources},
        GPU_UUID_order=worker.UUIDS,GPU6_excluded=True,visible_GPUs=6,execution='singleprocess CUDA model/layer placement; not DDP replication/FSDP2 or simultaneous sixGPUcompute proof',
        cohort='Separate32768-cap/GPUcheckpointingTrue/offload_embeddingFalse/offload_layersNone/noCPUweight placement derived cohort; originalr32alpha64/G2/BNPO/rewards/sampling/100stepscheduler unchanged.',
        combined_context_cap=32768,LoRA_rank=32,LoRA_alpha=64,original_max_steps=100,callback_stop_after_steps=2,actual_context_histogram=None,
        GPU_checkpointing=True,CPU_activation_offload_admitted=False,metadata_exceptions=['Source-backed CPUrotaryinvfreq constants<=4096elements','OptimizerCPUstep scalars','Empty/nonfloating savedtensor metadata','Explicit checkpoint/parameteraudit D2H, not trainingrelay'],
        measurements='Inherited actualhostwall/modelgenerate/rollout/reward/learner/initialhash/finalstandardcheckpoint andfirstgenuineupdate audit; synchronizeall6. ExistingTRLCPUlists provideEOS-inclusive rowlengths; no artificialpadding or extrapolated configured100rate.',
        MFU=None,HBM_bandwidth=None,qualified_PCIe_bandwidth=None,numerical_quality_or_speedup_qualified=False,
        runtime=dict(environment=env,working_directory='/output/work',inside_receipt='/output/reference.json',CPUs=[0,1,2,3],host_RAM_limit_GiB=48,
            worker_seconds=900,proposed_consumer_seconds=900,proposed_parent_seconds=1020,proposed_queue_seconds=1080,
            persistent_output_limit_MiB=512,per_file_RLIMIT_MiB=384,compilecache_proposed_limit_GiB=2,read_only_model_mounts=baseprep['root_only_runtime']['read_only_model_mounts']),
        held_runtime_gates=['Stock100reference mustclose first; preserveallcurrentpins','Freshrootowners/all7leases/identity/volumeRAMdisk/cachecapacity','Newrootcontroller forallsixUUIDs andpermissionswriteprobe; no existingAP reuse','Actualplannermustreturnandloadweightsacrossall6CUDA withoriginaltiedhead; fallback/CPUweights fail','ActualPEFT/Gemma4/sharedKVhook route andoptimizerCUDAplacement/finitegenuineupdate; no arithmeticpatch','ActualsavedfloatingactivationGPUguard andlow-overheadsharedKVcachedevice ledger; sourcecapability is not profiledpayloadproof','Actualrawtoken/trimEOScounts before600s qualification; no claim of32768-saturated occupancy','RelevantSM89/SM120 kernels andtrueAPI behavior mustpass actualfunctional screen'],
        preparation=dict(CPU=44,max_RAM_GiB=2,framework_GPU_model_payload_env_AP_Git_calls=0))
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
