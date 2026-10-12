"""CPU-only planner-default and original-placement audit proof; no GPU qualification."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
B = ROOT/'benchmarks/results/training_perf'
OLD = H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v2.py'
WORKER = H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v3.py'
PROOF = H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v3.json'
PREP = H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json'


def ref(path):
    assert path.stat().st_size <= 2**20
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def function(text, name):
    return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name == name)


def load(path):
    spec = importlib.util.spec_from_file_location('_source_only',path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class Device:
    def __init__(self,kind,index=None):self.type=kind;self.index=index
    def __str__(self):return self.type+(':'+str(self.index) if self.index is not None else '')
    def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)


class Value:
    shape=(2,);dtype='CPU_metadata_facade';requires_grad=True
    def __init__(self,device,count=2,floating=True):self.device=device;self.count=count;self.floating=floating
    def numel(self):return self.count
    def element_size(self):return 4
    def is_floating_point(self):return self.floating
    def data_ptr(self):return id(self)


def main():
    began=time.monotonic();assert not PROOF.exists() and not PREP.exists()
    old=OLD.read_text();new=WORKER.read_text()
    assert ref(OLD)['sha256']=='15768f8668f0345cc7e3605b880a334a1732998cd78ada1a879fea65a82ceb82'
    restored=new.replace('return dict(max_memory=budgets,prefer_head_device=0)',
        'return dict(max_memory=budgets,activation_reserve_bytes=2*2**30,prefer_head_device=0)')
    restored=restored.replace('BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED','BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED')
    restored=restored.replace('baseline32k_unsloth_large_GRPO32K_sharded_actual_v3','baseline32k_unsloth_large_GRPO32K_sharded_actual_v2')
    restored=restored.replace(ast.get_source_segment(restored,function(restored,'placement_audit')),
                              ast.get_source_segment(old,function(old,'placement_audit')))
    assert restored==old
    worker=load(WORKER)
    protected=[]
    for n in ast.parse(old).body:
        if isinstance(n,ast.FunctionDef) and n.name not in ('gpu_setup','placement_audit','run'):
            assert ast.dump(n,include_attributes=False)==ast.dump(function(new,n.name),include_attributes=False)
            protected.append(n.name)
    # The actual inherited Audit/update/reward/observer code is unchanged.
    for name in ('Audit','reward_wrapper','observed_loss','observe_method'):
        kind=ast.ClassDef if name=='Audit' else ast.FunctionDef
        a=next(n for n in ast.walk(function(old,'run')) if isinstance(n,kind) and n.name==name)
        c=next(n for n in ast.walk(function(new,'run')) if isinstance(n,kind) and n.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(c,include_attributes=False)
    fake=ModuleType('torch');fake.cuda=SimpleNamespace(device_count=lambda:3,
        get_device_properties=lambda d:SimpleNamespace(uuid=worker.UUIDS[d],name='CPU facade',major=12,minor=0),
        mem_get_info=lambda d:(24*2**30,32*2**30),can_device_access_peer=lambda i,j:True)
    previous=sys.modules.get('torch');previous_os=worker.os
    sys.modules['torch']=fake;worker.os=SimpleNamespace(environ={'UNSLOTH_PLACE_NO_PLACEMENT_PARAMS':'1'})
    try:planner,hardware=worker.gpu_setup()
    finally:
        worker.os=previous_os
        if previous is None:sys.modules.pop('torch',None)
        else:sys.modules['torch']=previous
    assert planner==dict(max_memory={0:22*2**30,1:22*2**30,2:22*2**30},prefer_head_device=0)
    assert 'activation_reserve_bytes' not in planner and len(hardware['P2P_capability'])==6
    planner_source=B/'unsloth-large-package-source-v1/unsloth_zoo/device_map_planner.py'
    text=planner_source.read_text();tree=ast.parse(text)
    plan=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plan_device_map')
    defaults=dict(zip([x.arg for x in plan.args.kwonlyargs],plan.args.kw_defaults))
    assert ast.literal_eval(defaults['activation_reserve_bytes']) is None
    assert ast.literal_eval(defaults['free_space_policy'])=='balanced'
    modeling=B/'unsloth103-placement-source-v1/transformers/modeling_utils.py'
    modeling_text=modeling.read_text()
    assert 'if device_map is not None and len(set(device_map.values())) > 1:' in modeling_text
    assert 'accelerate_dispatch(model, hf_quantizer, device_map' in modeling_text
    peft=B/'unsloth103-placement-source-v1/peft/peft_model.py'
    peft_tree=ast.parse(peft.read_text())
    peft_class=next(n for n in peft_tree.body if isinstance(n,ast.ClassDef) and n.name=='PeftModel')
    getter=next(n for n in peft_class.body if isinstance(n,ast.FunctionDef) and n.name=='__getattr__')
    assert 'getattr(self.base_model, name)' in ast.unparse(getter)
    params=[('layers.'+str(d)+'.lora_B',Value(Device('cuda',d))) for d in range(3)]
    buffers=[('rotary.inv_freq',Value(Device('cpu'),128)),('packed.weight_shape',Value(Device('cpu'),2,False))]
    model=SimpleNamespace(hf_device_map=None,named_parameters=lambda **kw:params,named_buffers=lambda **kw:buffers,
        get_input_embeddings=lambda:SimpleNamespace(weight=params[0][1]),get_output_embeddings=lambda:SimpleNamespace(weight=params[0][1]))
    states={params[0][1]:{'state':Value(Device('cuda',0)),'step':Value(Device('cpu'),1)}}
    result={'placement_audits':[]}
    worker.placement_audit(model,SimpleNamespace(state=states),result,'three_cards_original_map_absent')
    assert result['placement_audits'][-1]['hf_device_map'] is None and result['placement_audits'][-1]['actual_parameter_CUDA_indices']==[0,1,2]
    assert model.hf_device_map is None
    model.hf_device_map={'layer0':0,'layer1':'cuda:1','layer2':2}
    worker.placement_audit(model,SimpleNamespace(state=states),result,'three_cards_original_map_present')
    rejected=[]
    for label in ('absent_map_single_GPU','wrong_GPU_set','CPU_weight','CPU_buffer','CPU_map','incomplete_map','malformed_map','optimizer_offload','untied_head'):
        saved=(list(params),list(buffers),model.hf_device_map,model.get_output_embeddings,dict(states[params[0][1]]))
        if label=='absent_map_single_GPU':model.hf_device_map=None;params[:]=[('layer0',Value(Device('cuda',0)))]
        if label=='wrong_GPU_set':params[2]=('layer3',Value(Device('cuda',3)));model.hf_device_map=None
        if label=='CPU_weight':params[2]=('CPUlayer',Value(Device('cpu')))
        if label=='CPU_buffer':buffers.append(('unknown_floating',Value(Device('cpu'))))
        if label=='CPU_map':model.hf_device_map={'layer':'cpu'}
        if label=='incomplete_map':model.hf_device_map={'layer':0}
        if label=='malformed_map':model.hf_device_map='cuda:0'
        if label=='optimizer_offload':states[saved[0][0][1]]['state']=Value(Device('cpu'))
        if label=='untied_head':model.get_output_embeddings=lambda:SimpleNamespace(weight=Value(Device('cuda',0)))
        before=len(result['placement_audits'])
        try:
            try:worker.placement_audit(model,SimpleNamespace(state=states),result,label)
            except AssertionError:rejected.append(label)
            else:raise AssertionError(label+' admitted')
            assert len(result['placement_audits'])==before+1
            row=result['placement_audits'][-1]
            assert len(row['parameters'])==len(params) and len(row['buffers'])==len(buffers)
            if label=='absent_map_single_GPU':assert row['hf_device_map'] is None and row['actual_parameter_CUDA_indices']==[0]
        finally:
            params[:],buffers[:],model.hf_device_map,model.get_output_embeddings=saved[:4]
            states[params[0][1]]=saved[4]
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    prior=json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v2.json').read_text())
    for path,digest in prior['source_sha256'].items():assert ref(Path(path))['sha256']==digest
    proof=dict(schema='baseline32k_unsloth_large_GRPO32K_sharded_CPUproof_v3',passed=True,worker=ref(WORKER),protected_worker2=ref(OLD),
        exact_source_inverse_except_declared_planner_placement_metadata_and_version=True,unchanged_AST_functions=protected,
        original_Audit_reward_loss_observers_AST_unchanged=True,actual_gpu_setup_facade_auto_reserve_key_omitted=True,physical_min_free_minus2GiB_budget_retained=True,
        installed_planner_defaults=dict(activation_reserve_bytes=None,free_space_policy='balanced',source=ref(planner_source)),
        installed_TF58_multi_device_dispatch_source=ref(modeling),installed_PEFT_attribute_delegation_source=ref(peft),
        original_optional_map_never_injected=True,three_actual_parameter_GPU_indices_mandatory=True,
        actual_placement_guards_CPUfacade=True,complete_inventory_retained_before_every_guard=True,negative_cases=rejected,
        source_proofs_reused=[ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v2.json'),ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v1.json')],
        default_off=json.loads(default.stdout),framework_GPU_model_payload_DSO_Docker_AP_queue_env_Git_network_calls=0,
        synthetic_facades_not_runtime_or_numerical_qualification=True,seconds=time.monotonic()-began,maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=copy.deepcopy(prior)
    prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v3',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        status='CPU_SOURCE_PROVED_AUTO_BALANCED_ORIGINAL_MAP_RUNTIME_HELD',protected_three_GPU_packet=dict(worker=ref(OLD),PREP=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v2.json')),
        planner_contract='CUDA-only max_memory=min(free,total)-2GiB per admitted device and prefer_head_device0 retained. Omit explicitactivation_reserve_bytes; invoke installed None/balanced auto reserve instead of hard2GiB greedy-fit policy. Actual returned plan and real CUDA parameter residency must still use all3 cards; no CPU fallback.',
        placement_contract='Archive full actual original parameter/buffer inventory before guards. Optional original hf_device_map is metadata only and never inserted; when supplied it must matchCUDA0,1,2. Actual complete parameter CUDAset0,1,2 independently mandatory. CPUweight/unknownbuffer/optimizeroffload/tiedalias guards preserved.',
        known_failure='Actual parent4 passed native metadata/current103/import/peers and loaded original packed checkpoint+LoRA, then failed missing top-levelhf_device_map before any learner. Actual TF5.8 only attaches dispatch when planned device_map spans>1 card; missing map does not prove PEFT dropped one. Retained plannerlog allweightsCUDA0 explains failed intended-sharding setup; actual parameter inventory was not persisted byworker2.',
        preparation=dict(CPU=45,max_RAM_GiB=2,framework_GPU_model_payload_DSO_Docker_env_network_AP_Git_calls=0))
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED='1',HF_HOME='/env/receipts/large-sharded-v3-cache/hf',
        TRITON_CACHE_DIR='/env/receipts/large-sharded-v3-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v3-cache/inductor')
    prep['held_runtime_gates'].append('New rootparent5 must preserve actual narrow DAC_READ_SEARCH capability, Docker inspect CAP_DAC_READ_SEARCH canonical name and original readonly native-model inputs/stat identities. Worker3 requires new V3_ROOT_ALLOWED flag; no common environment or source edits.')
    sources=dict(prior['source_sha256'])
    for p in [OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v2.json',H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v2.py',
        WORKER,PROOF,Path(__file__).resolve(),planner_source,modeling,peft,B/'unsloth103-placement-source-v1/manifest.json',
        H/'baseline32k-unsloth-native-QAT-read-permission-v1.json',H/'baseline32k-unsloth-large-capability-canonicalization-v1.json']:
        sources[str(p)]=ref(p)['sha256']
    prep['source_sha256']=sources;prep['created_UTC']=datetime.now(timezone.utc).isoformat()
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))


if __name__=='__main__':main()
