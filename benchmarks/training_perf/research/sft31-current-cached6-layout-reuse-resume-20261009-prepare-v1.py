"""Source/metadata and tiny fake immutable layout tests; no model/framework reads."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType,SimpleNamespace

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-cached6-layout-reuse-resume-20261009-'
NATIVE=ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

class Tensor:
    def __init__(self,values,dtype):self.values=tuple(tuple(r) for r in values);self.dtype=dtype;self.shape=(len(self.values),len(self.values[0]));self.device='cpu';self._version=0
    def stride(self):return (self.shape[1],1)
    def t(self):return Tensor(zip(*self.values),self.dtype)
    def contiguous(self):return Tensor(self.values,self.dtype)
    def numel(self):return self.shape[0]*self.shape[1]
    def element_size(self):return 4 if self.dtype=='I32' else 2
    def storage_offset(self):return 0

def fake_native(helper,source):
    native=ModuleType('tiny_fake_native');native.__file__=str(NATIVE);scope=vars(native)
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_METRICS' for t in node.targets):scope['_METRICS']=ast.literal_eval(node.value)
    scope.update(torch=SimpleNamespace(int32='I32',bfloat16='BF16',cat=lambda items,dim:Tensor([row for item in items for row in item.values],items[0].dtype)),
                 require=helper.require,checkpoint_stat=lambda path:(1,2,3,4),CPU_LIMIT_BYTES=306561024,GPU_LAYER_LIMIT_BYTES=306561024,
                 _CPU_CACHE={},_GPU_CACHE={},_CPU_PREPARED_MIRROR_ENABLED=False,_NO_CPU_MIRROR_DEVICE=0,_CPU_INPUT_LAYOUT_CACHE_ENABLED=True,_CPU_INPUT_LAYOUT_CACHE={},_CPU_INPUT_LAYOUT_LAYER=None)
    exec(compile(helper.layout_function_source(source),'actual_original_layout_fixture','exec'),scope)
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='cache_readout');code=ast.get_source_segment(source,node)
    exec(compile(code,'actual_original_readout_fixture','exec'),scope);return native

def spec(layer,order=('q','k','k')):
    return dict(path='tiny_immutable_fixture',checkpoint_stat=(1,2,3,4),layer=layer,
                group_stems=tuple(f'L{layer}{x}' for x in order),group_shape=(3,32))

def pair_values(pair):return [(t.values,t.dtype,t.shape,t.stride()) for t in pair]

def fake_checks(helper,source):
    calls=[]
    class Reader:
        def __enter__(self):return self
        def __exit__(self,*args):return None
        def get_tensor(self,key):
            layer=int(key[1]);offset=100*layer+(10 if key[2]=='q' else 20)
            return Tensor([[offset+i for i in range(4)]],'I32') if key.endswith('weight_packed') else Tensor([[offset+512]],'BF16')
    fake=ModuleType('safetensors');fake.safe_open=lambda path,**kw:(calls.append((path,kw)) or Reader());previous=sys.modules.get('safetensors');sys.modules['safetensors']=fake
    checks=[]
    try:
        reference=fake_native(helper,source);expected=[]
        with helper.input_layout_reuse(reference,False):
            for layer in (0,1,0,1,0,1):expected.append(pair_values(reference._cpu_input_layout(spec(layer))))
        assert reference._METRICS['CPU_input_layout_misses']==6;control_opens=len(calls);calls.clear()
        candidate=fake_native(helper,source);original=(candidate._cpu_input_layout,candidate.cache_readout);first=None
        with helper.input_layout_reuse(candidate,True) as stats:
            for i,layer in enumerate((0,1,0,1,0,1)):
                pair=candidate._cpu_input_layout(spec(layer));assert pair_values(pair)==expected[i]
                if i==0:first=pair
                if i==2:assert pair is first
            assert candidate._METRICS['CPU_input_layout_misses']==2 and candidate._METRICS['CPU_input_layout_hits']==4
            assert len(calls)==2 and len(candidate._CPU_INPUT_LAYOUT_CACHE)==2 and stats['maximum_CPU_layout_bytes']==108
            assert candidate.cache_readout()['CPU_input_layout_scope']=='all240_immutable_original_CPU_input_layouts'
            reordered=candidate._cpu_input_layout(spec(0,('k','q','k')));assert pair_values(reordered)!=expected[0]
        assert original==(candidate._cpu_input_layout,candidate.cache_readout) and stats['methods_restored'] and stats['owned_cache_empty_after_close']
        checks.extend(['Actual original cat/transpose code yields identical ordered I32/BF16 fixture bytes/shapes/strides','Duplicate K-for-V stems preserved; reordered group keys do not collide','Warmup/update-like layer revisits reduce checkpoint opens6to2 with exact object reuse','Normal exit restores original layout/readout and releases owned CPU cache'])
        for failure in ('exception','mutation','checkpoint_identity','capacity'):
            n=fake_native(helper,source);original=(n._cpu_input_layout,n.cache_readout)
            try:
                with helper.input_layout_reuse(n,True) as st:
                    p=n._cpu_input_layout(spec(0))
                    if failure=='exception':raise RuntimeError('Injected fixture exception')
                    if failure=='mutation':p[0]._version+=1;n._cpu_input_layout(spec(0))
                    if failure=='checkpoint_identity':bad=spec(0);bad['checkpoint_stat']=(9,2,3,4);n._cpu_input_layout(bad)
                    if failure=='capacity':n._METRICS['CPU_input_layout_bytes']=helper.CAP;n._cpu_input_layout(spec(1))
            except RuntimeError:pass
            else:raise AssertionError('Missing rejection: '+failure)
            assert original==(n._cpu_input_layout,n.cache_readout) and st['methods_restored'] and st['owned_cache_empty_after_close']
            checks.append(f'Actual {failure} rejection restores original methods/cache')
        return dict(checks=checks,control_checkpoint_opens=control_opens,candidate_distinct_group_opens=2,fixture_only=True,real_framework_or_model_payload_used=False)
    finally:
        if previous is None:sys.modules.pop('safetensors',None)
        else:sys.modules['safetensors']=previous

def main():
    assert sorted(os.sched_getaffinity(0))==[44] and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(90);began=time.monotonic()
    helper=load('held_layout_helper',HERE/(PREFIX+'helper-v1.py'));worker=load('held_layout_worker',HERE/(PREFIX+'worker-v1.py'));controller=load('held_layout_controller',HERE/(PREFIX+'controller-v1.py'))
    source=NATIVE.read_text();assert sha(NATIVE)==helper.NATIVE_SHA;fork=helper.fork_source(source)
    assert fork.replace(helper.NEW_LIMIT,helper.OLD_LIMIT,1).replace(helper.KEEP,helper.EVICT,1)==source
    fake=fake_checks(helper,source)
    oldAP=worker.original.AP;old=read(oldAP);qualified=HERE/'sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json'
    assert sha(qualified)=='dd18073df230cbdd865cbddfa7539e5c3df6dd856e6caee80a51b5f514b41733'
    selected=Path(old['selected_worker_snapshot']).read_text();same=worker.original.initializer_only_source(selected)
    assert same.replace(worker.original.AFTER,worker.original.BEFORE,1)==selected
    tree=ast.parse((HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py').read_text());raw=(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py').read_text()
    main_source=ast.get_source_segment(raw,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main'))+'\n';wrapper=worker.route_main_source(main_source)
    assert 'with _layout_reuse_context(native,args.output,rank,args.mode):' in wrapper and 'executed=instrument_source(source)' in wrapper
    compile(controller.controller_source(),'<held_layout_controller>','exec');compile(wrapper,'<held_layout_worker>','exec')
    # Inspect the actual worker run's source routing without importing its later-stage framework.
    body=inspect.getsource(worker.run);assert 'Same current row-only initializer in both arms' in body and 'globals_.update(_layout_reuse_context=layout_context)' in body
    own=[HERE/(PREFIX+x) for x in ('helper-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py')]
    decision=HERE/'sft31-current-cached6-profile-retained-resume-20261009-decision-v1.json';old_owner=HERE/'sft31-packed-layer-owner-full-v1.py'
    sources={**old['source_sha256'],str(oldAP):sha(oldAP),str(qualified):sha(qualified),str(decision):sha(decision),str(old_owner):sha(old_owner),**{str(p):sha(p) for p in own}}
    assert all(Path(p).stat().st_size<=64*2**20 and sha(p)==s for p,s in sources.items())
    proof=dict(schema='current_cached6_immutable_CPU_layout_reuse_source_proof_v1',status='PASS_HELD_SOURCE_AND_FAKE_IMMUTABLE_INPUT_CONTRACT',whole_native_source_inverse=True,native_source=pin(NATIVE),native_layout_fork_sha256=hashlib.sha256(fork.encode()).hexdigest(),same_row_only_training_source_both_arms=True,
               original_SFT_row_only_source_sha256=hashlib.sha256(same.encode()).hexdigest(),wrapper_source_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),controller_source_sha256=hashlib.sha256(controller.controller_source().encode()).hexdigest(),
               unchanged_native_prepare_gpu_cache_fsdp_optimizer_math=True,observer_v1_v2_sources_unchanged=True,fake_immutable_tests=fake,
               all240_residency=dict(per_rank_bytes=helper.CAP,one_layer_original_bytes=306561024,maximum_extra_per_rank_bytes=helper.CAP-306561024,six_rank_total_bytes=6*helper.CAP,original_selector_geometry='410 modules/240 exact ordered fused groups, including duplicate K-for-V'),
               preceding_candidate='Synchronous packed-owner backward path gathers packed weights and decodes BF16 on compute stream; it does not replace current CPU input-layout cat/transpose path.',
               resources=dict(CPU_affinity=[44],math_threads=1,AS_limit_bytes=2**30,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_GPU_model_checkpoint_archive_calls=0))
    assert 'torch' not in sys.modules and proof['resources']['peak_RSS_bytes']<2**30
    proofpath=HERE/(PREFIX+'source-proof-v1.json');write(proofpath,proof);sources[str(proofpath)]=sha(proofpath)
    prep=copy.deepcopy(old);prep.pop('root_source_admission');prep.update(schema='current_cached6_immutable_CPU_layout_reuse_pair_preparation_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=worker.LABEL,default_off=True,dispatch_allowed=False,hold_reason='Root source, live ownership,208GiB residency and quiet-window admission required.',source_sha256=sources)
    argv=old['worker_arguments_by_arm']['candidate'];prep['worker_arguments_by_arm']={'control':argv,'candidate':argv};prep['budget'].update(worker_seconds=600,queue_seconds=1440)
    prep['pair_resource_envelope'].update(per_rank_worker_seconds=600,per_child_torchrun_seconds=630,pair_controller_seconds=1380,queue_seconds=1440)
    prep['current_candidate_binding']={'admitted_plan':pin(oldAP),'qualified_readout':pin(qualified)}
    prep['layout_reuse']=dict(unique_groups=240,cap_bytes_per_rank=helper.CAP,extra_vs_one_layer_cap_bytes_per_rank=helper.CAP-306561024,only_candidate=True,scope='All immutable original CPU packed/scales input orientations within one child, warmup through six continuous updates; explicit cleanup after final exports.',key='Exact original(path,ordered group_stems,group_shape); immutable checkpoint stat checked on every access, tensor identity/version checked on hits.',representation='Original I32 packed/BF16 scales cat+transpose+contiguous retained exactly; no GPU prepared-cache/FSDP/scheduler/arithmetic change.')
    prep['performance_cohort']=dict(name='Fresh current row-only cached6 layout-lifetime pair',baseline='Fresh control uses the currently qualified row-only initializer and original one-layer CPU input-layout cache.',quality_evaluation_included=False,input_tokens=58910,target_tokens=2365,training_updates_per_arm=6,warmup_per_arm=1,incompatible_with_original_dense_initializer_control=True)
    prep['pilot_quality_reuse']['reuse_pending_actual_source_protocol_initialization_and_export_joins']=True
    prep['pilot_quality_reuse']['original_policy_unchanged']=True
    prep['qualification_gates']['quality']='No fresh NLL or broader qualification. Pure immutable input-layout lifetime change: require actual immutable versions/representations and source/init/batch/optimizer/complete export joins. Floating state differences are diagnostics; source-only/fake checks do not prove training quality.'
    prep['qualification_gates']['performance']='Fresh matching current row-only control/candidate, same six updates and hardware/resources. Separate warmup/setup, measured-loop time/energy and complete child time/board energy. Require actual closed complete exports, cache cleanup and quiet isolation before promotion. Do not compound gains with older dense-initializer baseline.'
    prep['cost_decision']=dict(decision='Determine whether lifetime-only CPU input-layout reuse yields a substantial current cached6 whole-child/loop improvement while preserving original represented inputs, source protocol and complete trajectory/state.',why_cheaper_evidence_insufficient='Actual retained current update exposed23.53–27.56s CPU layout union with6.82–20.40s no-tracked-GPU overlap. Fake source tests prove memoization semantics but cannot measure distributed shared memory/cache contention, cold warmup cost or whole-child gain. No second profile or new heldout calls is requested.',maximum_original_updates=12,maximum_original_warmups=2,maximum_new_heldout_forward_calls=0,rank_seconds=600,child_seconds=630,controller_seconds=1380,queue_seconds=1440,maximum_GPU_hours=2.4,expected_typical_cost_reference_seconds=675,expected_gain=None,stop='Original ownership/RSS208GiB/VRAM/time/artifact guards; fail fast on immutable version/key/cap violations. First candidate child failure stops the pair.')
    prep['source_inverse']=dict(native_complete_byte_inverse=True,original_SFT_row_only_source_both_arms_SHA256=proof['original_SFT_row_only_source_sha256'],initializer_only_wrapper_source_SHA256=proof['wrapper_source_sha256'],controller_wrapper_source_SHA256=proof['controller_source_sha256'],arithmetic_and_GPU_scheduler_changes=0)
    write(worker.PREP,prep)
    manifest=dict(label=worker.LABEL,kind='performance',gpus=list(range(6)),command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--plan',str(worker.AP),'--output','{output}'],cpu_threads=24,worker_threads=4,max_ram_gib=208,max_gpu_memory_mib=prep['budget']['GPU_memory_MiB'],timeout_seconds=1440,default_off=True,dispatch_allowed=False,diagnostic_timing=False,environment={},decision=prep['cost_decision']['decision'],hold_reason=prep['hold_reason'],source_sha256={**sources,str(worker.PREP):sha(worker.PREP)})
    mf=HERE/(PREFIX+'manifest-preparation-v1.json');write(mf,manifest)
    print(json.dumps(dict(preparation=pin(worker.PREP),manifest=pin(mf),source_proof=pin(proofpath),sources=len(sources),source_bytes=sum(Path(p).stat().st_size for p in sources),resources=proof['resources'])))
    signal.alarm(0)

if __name__=='__main__':main()
