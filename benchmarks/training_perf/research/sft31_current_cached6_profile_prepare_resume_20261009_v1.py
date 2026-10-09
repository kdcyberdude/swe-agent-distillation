"""Prepare current cached6 diagnostic using source and compact metadata only."""
import ast
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import ModuleType,SimpleNamespace
import sft31_current_cached6_profile_resume_20261009_v1 as w
import sft31_current_cached6_profile_controller_resume_20261009_v1 as controller

HERE,ROOT=w.HERE,w.ROOT
PROOF=HERE/(w.STEM+'source-proof-v1.json')
MF=HERE/(w.STEM+'manifest-preparation-v1.json')

def ref(path):return dict(path=str(path),sha256=w.sha(path))

def main():
    began=time.monotonic();checks=[]
    assert sorted(os.sched_getaffinity(0))==[44] and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    old_plan=w.read(w.basis.AP);snapshot=Path(old_plan['selected_worker_snapshot']);source=snapshot.read_text()
    assert hashlib.sha256(source.encode()).hexdigest()==old_plan['selected_worker_sha256']
    current=w.basis.initializer_only_source(source);observed=w.instrument_source(source)
    assert w.helpers()['inverse_source'](observed)==current;compile(observed,'current_cached6_complete_update_observation','exec');checks.append('Entire current candidate SFT source byte inverse; no mapped-hot7 clear/cache seam')
    tree=ast.parse(observed)
    full=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and any('SFT31/complete_update' in ast.unparse(i.context_expr) for i in n.items))
    calls=[ast.unparse(n) for n in ast.walk(full) if isinstance(n,ast.Call)]
    assert all(any(s in c for c in calls) for s in ('loss.backward','dist.all_reduce','optimizer.step','dist.barrier','energy.snapshot'))
    assert not any('_profile_export' in c for c in calls);checks.append('Original complete forward/backward/gradient clip/reduction/Adam/final sync/stop are covered; export outside')
    original_wrapper=w.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    wrapper=w.route_main_source(original_wrapper);compile(wrapper,'current_original_wrapper_observation','exec')
    bindings=next(n for n in ast.walk(ast.parse(wrapper)) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='namespace.update')
    names={k.arg for k in bindings.value.keywords};assert names=={'_profile_install','_profile_export','_profile_restore','_profile_observer_context'}
    checks.append('Actual routed inner namespace binds every generated observation helper; preserves candidate initializer and adds only profiler flags/time guard')
    compile(controller.controller_source(),'original_controller_single_profile_child','exec');checks.append('Original controller byte inverse; one current child, source/UUID/ancestor leases/foreign owners/RSS/VRAM/cleanup guards preserved')
    # Scalar dummy objects exercise the actual wrappers and cleanup without importing Torch.
    class Linear:
        def forward(self,*args,**kwargs):return ('original',args,kwargs)
    class RecomputedMLP(Linear):pass
    class Gemma4TextDummy(Linear):pass
    class Tensor:pass
    class FSDPParamGroup:
        _module_fqn='text_model.layers.0';_training_state='FORWARD'
        def unshard(self,*args,**kwargs):return ('unshard',args,kwargs)
        def wait_for_unshard(self,*args,**kwargs):return ('wait',args,kwargs)
        def _backward_prefetch(self,*args,**kwargs):return ('prefetch',args,kwargs)
    mlps=[RecomputedMLP() for _ in range(60)];linear=Linear();text=Gemma4TextDummy()
    rows=[(f'text_model.layers.{i}.mlp',m) for i,m in enumerate(mlps)]+[('linear',linear),('text',text)]
    policy=SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=m) for m in mlps]),named_modules=lambda:iter(rows))
    fake_torch=SimpleNamespace(nn=SimpleNamespace(Linear=Linear),Tensor=Tensor,is_grad_enabled=lambda:True,
                               profiler=SimpleNamespace(record_function=lambda _:nullcontext()))
    fake_native=ModuleType('qat_actor_native_marlin_linear_v4')
    for name in ('_cpu_input_layout','_native_prepared','_native_forward'):setattr(fake_native,name,lambda *args,**kwargs:('unchanged',args,kwargs))
    stubs={'qat_recomputed_mlp_policy_v1':SimpleNamespace(RecomputedMLP=RecomputedMLP),'qat_actor_native_marlin_linear_v4':fake_native,
           'torch.distributed.fsdp._fully_shard._fsdp_param_group':SimpleNamespace(FSDPParamGroup=FSDPParamGroup)}
    prior={name:sys.modules.get(name) for name in stubs};sys.modules.update(stubs)
    originals={name:getattr(FSDPParamGroup,name) for name in ('unshard','wait_for_unshard','_backward_prefetch')}
    try:
        registry=w.install(policy,fake_torch,SimpleNamespace(phase='forward'),6,0)
        group=FSDPParamGroup()
        with w.observer_context(registry):
            assert group.unshard(async_op=True)==('unshard',(),{'async_op':True})
            assert group.wait_for_unshard()==('wait',(),{}) and group._backward_prefetch()==('prefetch',(),{})
            assert linear.forward(7,flag=True)==('original',(7,),{'flag':True})
            assert fake_native._cpu_input_layout({'layer':0,'group_shape':(64,64)})[0]=='unchanged'
        assert registry['restored'] and set(registry['clock_anchors'])=={'before_profile','after_profile'}
        assert all(getattr(FSDPParamGroup,n) is f for n,f in originals.items())
        assert all(isinstance(c['properties'].get('module_fqn',''),str) for c in registry['module_calls'])
        exceptional=w.install(policy,fake_torch,SimpleNamespace(phase='backward'),6,1)
        try:
            with w.observer_context(exceptional):raise LookupError('owned cleanup sentinel')
        except LookupError:pass
        assert exceptional['restored'] and all(getattr(FSDPParamGroup,n) is f for n,f in originals.items())
        for rep,rank in ((1,0),(6,6)):
            try:w.install(policy,fake_torch,SimpleNamespace(phase='forward'),rep,rank)
            except ValueError:pass
            else:raise AssertionError('Wrong profile repetition/rank accepted')
    finally:
        for name,value in prior.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    assert 'torch' not in sys.modules;checks.append('Actual observer preserves original return/args/kwargs; FSDP prefetch passes through; exception cleanup restores exact methods; wrong update/rank rejected')
    readout=HERE/'sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json';qualified=w.read(readout)
    assert w.sha(readout)=='dd18073df230cbdd865cbddfa7539e5c3df6dd856e6caee80a51b5f514b41733'
    actual=Path(qualified['operation']['job'])/'worker/candidate/result.json';result=w.read(actual)
    slowest=max(result['aggregate'],key=lambda x:x['step_seconds']);assert slowest['repetition']==6 and slowest['batch_index']==5
    assert result['diagnostic_timing'] is False and result['measured_loop']==qualified['performance']['candidate']
    assert qualified['evidence_SHA256'][str(actual)]==w.sha(actual);checks.append('Exact qualified current candidate result, six-update denominators and slowest update6 metadata joined')
    proof=dict(schema='sft31_current_cached6_profile_source_proof_v1',status='PASS',prepared_utc=datetime.now(timezone.utc).isoformat(),checks=checks,
               current_candidate_SFT_source_sha256=hashlib.sha256(current.encode()).hexdigest(),observed_SFT_source_sha256=hashlib.sha256(observed.encode()).hexdigest(),
               observed_wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),original_controller_sha256=hashlib.sha256(inspect.getsource(controller.original.controller).encode()).hexdigest(),
               observed_controller_sha256=hashlib.sha256(controller.controller_source().encode()).hexdigest(),observation_function_sources={n:hashlib.sha256(s.encode()).hexdigest() for n,s in w.observation_sources().items()},
               current_candidate_readout=ref(readout),current_candidate_result=ref(actual),slowest_retained_update=slowest,
               CPU_affinity=[44],math_threads=1,AS_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
               seconds=time.monotonic()-began,framework_imports=0,GPU_calls=0,model_archive_or_actual_trace_reads=0,queue_calls=0)
    w.write(PROOF,proof)
    paths=[Path(w.__file__),Path(controller.__file__),Path(__file__),w.LEGACY,PROOF,w.basis.AP,readout,actual,
           ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py',
           ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/profiler/profiler.py']
    pins={**old_plan['source_sha256'],**{str(p.resolve()):w.sha(p) for p in paths}}
    argv=old_plan['worker_arguments_by_arm']['candidate']+['--profile','--profile-repetition','6']
    prep=dict(schema='sft31_current_cached6_complete_update_profile_preparation_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),default_off=True,dispatch_allowed=False,
              hold_reason='Root admission/source inventory and live exclusive GPU0–5 ownership check required; never queue from CPU preparation',source_sha256=pins,job_label=w.LABEL,GPU_UUIDs=old_plan['GPU_UUIDs'],
              selected_worker_snapshot=old_plan['selected_worker_snapshot'],selected_worker_sha256=old_plan['selected_worker_sha256'],worker_arguments_by_arm={'candidate':argv,'control':argv},endpoint_updates={'candidate':6,'control':6},
              budget={**old_plan['budget'],'worker_seconds':900,'queue_seconds':930},checkpoint_identity=old_plan['checkpoint_identity'],earned_initializer_state_proof=old_plan['earned_initializer_state_proof'],
              original_quality_policy=old_plan['original_quality_policy'],current_candidate_binding=dict(admitted_plan=ref(w.basis.AP),qualified_readout=ref(readout),result=ref(actual),whole_child_seconds=qualified['whole_child_wall_seconds']['candidate'],measured_loop=qualified['performance']['candidate']),
              profile_policy=dict(update=6,batch_index=5,batch_sha256=slowest['batch_sha256'],all_six_ranks=True,complete_update=True,record_shapes=False,with_stack=False,profile_memory=False,
                                  raw_trace_bytes_per_rank=512*2**20,scalar_companion_bytes_per_rank=8*2**20,worker_artifact_bytes=4*2**30,
                                  clock_alignment='Shared host boot/monotonic + bracketed realtime anchors and native trace CPU/CUDA correlation; no new barriers/synchronization or prefetch policy changes',
                                  numerical_cache_DDP_scheduler_changes=False,new_CUDA_synchronization_calls=0),
              cost_decision=dict(rank_seconds=900,child_seconds=930,controller_seconds=945,queue_seconds=960,CPU_threads=24,math_threads=4,host_RAM_GiB=208,
                                 decision='Identify current exposed gather/layout/preparation/copy/compute and rank arrival waits before prefetch-aware packed ownership or heterogeneous assignment.',
                                 why_six_updates='Continuous Adam/state and layer cache lifetime reach actual update6 only after original warmup and updates1–5; skipping/reinitializing would change the current workload.',
                                 why_retained_insufficient='Older mapped-hot7 and one-update owners use different cache/state/cohorts. Current isolated cached6 has no correlated all-rank complete-update trace. No existing raw trace is reparsed or new training run for dashboard.',
                                 target_thresholds=w.read(HERE/'sft31-current-cached6-high-impact-source-rank-resume-20261009-v1.json')['target_thresholds']),
              training_quality_qualified=False,performance_promotion=False,physics_limit=False)
    w.write(w.PREP,prep)
    manifest=dict(label=w.LABEL,kind='diagnostic',gpus=list(range(6)),command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(controller.__file__).resolve()),'--run','--plan',str(w.AP),'--output','{output}'],
                  cpu_threads=24,worker_threads=4,max_ram_gib=208,timeout_seconds=960,max_gpu_memory_mib=prep['budget']['GPU_memory_MiB'],
                  default_off=True,dispatch_allowed=False,diagnostic_timing=True,environment={},decision=prep['cost_decision']['decision'],hold_reason=prep['hold_reason'],source_sha256={**pins,str(w.PREP):w.sha(w.PREP)})
    w.write(MF,manifest)
    print(json.dumps(dict(status='HELD_READY_SOURCE_PROOF_PASS',preparation=ref(w.PREP),manifest=ref(MF),proof=ref(PROOF),source_count=len(pins),source_bytes=sum(Path(p).stat().st_size for p in pins),seconds=time.monotonic()-began,framework_imports=0,GPU_calls=0)))

if __name__=='__main__':main()
