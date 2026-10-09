"""Bounded source-only proof and held packet; never queue or invoke framework/Docker."""
from contextlib import nullcontext
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
import sft31_host_layout_critical_profile_resume_20261008_worker_v3 as w
import sft31_host_layout_critical_profile_resume_20261008_readout_v3 as r
HERE,STEM,ROOT = w.HERE,w.STEM,w.ROOT


def ref(path):
    path=Path(path);assert path.stat().st_size<8*2**20
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def main():
    began=time.monotonic();checks=[]
    assert sorted(os.sched_getaffinity(0))==[46] and os.environ['CUDA_VISIBLE_DEVICES']==''
    def check(name,ok):assert ok,name;checks.append(name)
    snapshot=Path(w.host.prior.read(HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-preparation-v3.json')['selected_worker_snapshot'])
    original=snapshot.read_text();fork=w.fork_source(original);compile(fork,'actual_profile_source_fork','exec')
    check('whole_selected_SFT_source_byte_inverse_exact',w.inverse_source(fork)==original)
    tree=ast.parse(fork)
    full=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and any('SFT31/complete_update' in ast.unparse(x.context_expr) for x in n.items))
    names=[ast.unparse(n) for n in ast.walk(full) if isinstance(n,ast.Call)]
    check('profile_covers_actual_backward_reduce_Adam_finalsync_stop',all(any(s in n for n in names) for s in ('loss.backward','dist.all_reduce','optimizer.step','dist.barrier','energy.snapshot')))
    check('export_after_profile_stop_outside_complete_update',not any('_profile_export' in n for n in names))
    # Execute actual routed inner namespace and actual generated context, with no model arithmetic.
    import inspect
    main_source=inspect.getsource(w.host.ORIGINAL_MAIN)
    for a,b,n in tuple((a,b.replace('Bounded700s','Bounded540s'),n) for a,b,n in w.host.MAIN_ROUTES)+(w.NAMESPACE_ROUTE,):
        assert main_source.count(a)==n;main_source=main_source.replace(a,b)
    assignment=next(n for n in ast.walk(ast.parse(main_source)) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='namespace' for t in n.targets))
    actual_main=w.prepared().main
    frame={'worker':snapshot}
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(w.__file__)+':actual_inner_namespace','exec'),actual_main.__globals__,frame)
    inner=frame['namespace'];helpers={'_profile_install':w.install,'_profile_export':w.export,
        '_profile_restore':w.restore,'_profile_observer_context':w.observer_context}
    check('actual_inner_exec_namespace_resolves_every_generated_profile_helper',
        all(inner.get(k) is v for k,v in helpers.items()) and set(helpers)<=set(actual_main.__code__.co_names)
        and {n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)
             and n.id.startswith('_profile_')}-{'_profile_registry'}==set(helpers))
    probe=ast.With(items=copy.deepcopy(full.items),body=ast.parse('probe()').body,type_comment=None)
    probe_code=compile(ast.fix_missing_locations(ast.Module(body=[probe],type_ignores=[])),str(w.__file__)+':actual_generated_context','exec')
    def run_context(registry,torch,call):
        env={**inner,'_profile_registry':registry,'profile':nullcontext(),'observation':nullcontext(),
            'repetition':0,'profiled':False,'nullcontext':nullcontext,'torch':torch,'probe':call}
        exec(probe_code,env)
    old_namespace={'__name__':'__main__','__file__':str(snapshot),'_profile_registry':None,'profile':nullcontext(),
        'observation':nullcontext(),'repetition':0,'profiled':False,'nullcontext':nullcontext,'probe':lambda:None}
    try:exec(probe_code,old_namespace)
    except NameError as error:check('v1_actual_inner_namespace_reproduces_first_observer_NameError',"_profile_observer_context" in str(error))
    else:raise AssertionError('Original missing binding must fail')
    check('generated_SFT_profile_body_identical_to_failed_v1',hashlib.sha256(fork.encode()).hexdigest()==
        r.read(HERE/(STEM+'CPU-proof-v1.json'))['executed_source_fork_sha256'])
    # Exercise actual observer bodies with scalar dummy objects, never model tensors.
    primary = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
    chunk = ROOT/'grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py'
    recompute = ROOT/'grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py'
    factory = ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
    factory_text = factory.read_text()
    check('pinned_factory_requires_exact_sixty_RecomputedMLPs',
        '"mlp": sum(type(l.mlp) is RecomputedMLP for l in layers)' in factory_text
        and '"mlp": 60' in factory_text and 'from qat_recomputed_mlp_policy_v1 import RecomputedMLP' in factory_text)
    shard_calls = [ast.unparse(n.args[0]) for n in ast.walk(ast.parse(factory_text)) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='fully_shard']
    check('FSDP_wraps_decoder_layers_and_policy_never_MLP',shard_calls==['policy','layer'] or shard_calls==['layer','policy'])
    check('installed_decoder_and_pinned_factories_replace_MLP_in_order',
        'self.mlp = Gemma4TextMLP(config, layer_idx)' in primary.read_text()
        and 'layer.mlp = ChunkedMLP(layer.mlp)' in chunk.read_text()
        and 'layer.mlp = RecomputedMLP(layer.mlp)' in recompute.read_text())
    class Module:pass
    class Linear(Module):
        def __init__(self,*args,**kwargs):pass
    class Tensor:
        shape=(2,3);dtype='torch.bfloat16';device='cuda:0'
        def stride(self):return (3,1)
    scope={'nn':types.SimpleNamespace(Module=Module,Linear=Linear),'Gemma4TextConfig':object,'ACT2FN':{'silu':lambda x:x}}
    class_refs=[]
    for path,name in ((primary,'Gemma4TextMLP'),(chunk,'ChunkedMLP'),(recompute,'RecomputedMLP')):
        definition=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name==name)
        exec(compile(ast.Module(body=[definition],type_ignores=[]),str(path)+':actual_class_definition','exec'),scope)
        class_refs.append({'class':name,'source':ref(path),'line':definition.lineno,
            'AST_sha256':hashlib.sha256(ast.dump(definition,include_attributes=False).encode()).hexdigest()})
    MLP=scope['RecomputedMLP'];sentinel=object();count={}
    config=types.SimpleNamespace(num_hidden_layers=60,num_kv_shared_layers=10,use_double_wide_mlp=True,
        hidden_size=5376,intermediate_size=21504,hidden_activation='silu')
    modules=[MLP(scope['ChunkedMLP'](scope['Gemma4TextMLP'](config,i))) for i in range(60)]
    for module in modules:module.forward=lambda *args:sentinel
    check('source_declared_actual_class_hierarchy_and_doublewide_metadata',
        MLP.__name__=='RecomputedMLP' and issubclass(MLP,scope['ChunkedMLP'])
        and all(type(m) is MLP for m in modules) and modules[0].intermediate_size==21504
        and modules[59].intermediate_size==43008 and sum('Gemma4TextMLP' in type(m).__name__ for m in modules)==0)
    assert 'qat_recomputed_mlp_policy_v1' not in sys.modules
    fixture_module=types.ModuleType('qat_recomputed_mlp_policy_v1');fixture_module.RecomputedMLP=MLP
    sys.modules[fixture_module.__name__]=fixture_module
    def fn(name):
        def original(*args):count[name]=count.get(name,0)+1;return sentinel
        return original
    native=types.ModuleType('qat_actor_native_marlin_linear_v4')
    originals={name:fn(name) for name in ('_cpu_input_layout','_native_prepared','_native_forward')}
    for name,value in originals.items():setattr(native,name,value)
    assert native.__name__ not in sys.modules;sys.modules[native.__name__]=native
    torch=types.SimpleNamespace(nn=types.SimpleNamespace(Linear=Linear),Tensor=Tensor,is_grad_enabled=lambda:True,
        profiler=types.SimpleNamespace(record_function=lambda _:nullcontext()))
    arithmetic=types.SimpleNamespace(phase='forward')
    layers=[types.SimpleNamespace(mlp=m) for m in modules]
    def policy_for(layer_items,named_items):
        return types.SimpleNamespace(text_model=types.SimpleNamespace(layers=layer_items),named_modules=lambda:iter(named_items))
    named=list(zip(w.MLP_NAMES,modules));policy=policy_for(layers,named)
    def rejected(label,bad):
        try:inner['_profile_install'](bad,torch,arithmetic,1,0)
        except ValueError:check(label,True)
        else:raise AssertionError(label)
    rejected('selector_rejects_missing_layer',policy_for(layers[:-1],named))
    rejected('selector_rejects_duplicate_MLP_identity',policy_for(layers[:-1]+[layers[0]],named))
    rejected('selector_rejects_wrong_source_class',policy_for(layers[:-1]+[types.SimpleNamespace(mlp=scope['ChunkedMLP'](modules[-1]))],named))
    rejected('selector_rejects_missing_named_module_path',policy_for(layers,named[:-1]))
    rejected('selector_rejects_wrong_named_module_path',policy_for(layers,[('wrong',modules[0])]+named[1:]))
    registry=inner['_profile_install'](policy,torch,arithmetic,1,0);spec={'layer':0,'group_shape':[21504,5376]}
    def positive():
        assert modules[0].forward(Tensor()) is sentinel
        assert native._cpu_input_layout(spec) is native._native_prepared(spec,None) is native._native_forward(Tensor(),spec) is sentinel
    run_context(registry,torch,positive)
    check('actual_scalar_observer_preserves_same_objects_calls_and_methods',registry['restored'] and all(getattr(native,k) is v for k,v in originals.items()) and all(v==1 for v in count.values()))
    check('observer_retains_only_scalar_input_metadata',registry['module_calls'][0]['input_metadata']==[{'shape':[2,3],'stride':[3,1],'dtype':'torch.bfloat16','device':'cuda:0'}])
    registry=inner['_profile_install'](policy,torch,arithmetic,1,5)
    def failure():raise ValueError('original bounded fixture failure')
    try:run_context(registry,torch,failure)
    except ValueError:pass
    check('actual_exception_context_restores_methods',registry['restored'] and all(getattr(native,k) is v for k,v in originals.items()))
    actual_mlp_properties=[item for item in registry['module_properties'] if item['module_class']==w.MLP_CLASS]
    check('source_selector_and_companion_resolve_same_sixty_real_class_paths',
        len(actual_mlp_properties)==60 and {item['module_name'] for item in actual_mlp_properties}==set(w.MLP_NAMES))
    # Exercise the exact new strict readout companion gate without replacing reader globals.
    qualification=next(n for n in ast.parse(Path(r.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='qualify')
    loop=next(n for n in qualification.body if isinstance(n,ast.For) and any(isinstance(t,ast.Name) and t.id=='rank' for t in ast.walk(n.target)))
    gate=next(n for n in loop.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='mlps' for t in n.targets))
    index=loop.body.index(gate);companion_gate=compile(ast.Module(body=loop.body[index:index+2],type_ignores=[]),str(r.__file__)+':actual_MLP_companion_gate','exec')
    exec(companion_gate,{'worker':w,'require':w.require,'companion':{'module_properties':registry['module_properties']}})
    try:exec(companion_gate,{'worker':w,'require':w.require,'companion':{'module_properties':registry['module_properties'][:-1]}})
    except ValueError:check('strict_readout_rejects_missing_actual_MLP_path',True)
    else:raise AssertionError('Companion missing MLP must fail')
    del sys.modules[native.__name__];del sys.modules[fixture_module.__name__]
    r.configure();parsed=r.parsed_functions()
    def event(index,name,thread,a,b,external=None,seq=None,fwd=None,cat='cpu_op',corr=None,pid=100):
        return dict(index=index,name=name,category=cat,pid=pid,thread=thread,start=a,end=b,duration=b-a,external=external,sequence=seq,fwd_thread=fwd,correlation=corr,device=0,stream=7)
    label='SFT31/critical/rank0/update1/forward/call0/layer0/Linear'
    companion={'rank':0,'module_calls':[dict(ordinal=0,label=label,module_name='layer0',module_class='Linear',properties={},rank=0,repetition=1,source_phase='forward',grad_enabled=True,input_metadata=[])],
        'tensor_values_captured':0,'tensor_references_retained':0,'original_methods_restored':True}
    cpu=[event(0,label,10,0,20,cat='user_annotation'),event(1,'aten::mm',10,2,4,10,9,0),event(2,'MmBackward0',11,30,40,21,9,1)]
    flow=[dict(id=9,ph='s',pid=100,thread=10,ts=2),dict(id=9,ph='f',pid=100,thread=11,ts=30)]
    runtime=[event(0,'cudaLaunchKernel',10,2.1,2.2,10,corr=10,cat='cuda_runtime'),event(1,'cudaLaunchKernel',11,30.1,30.2,21,corr=21,cat='cuda_runtime')]
    kernels=[event(0,'forward',7,5,8,10,cat='kernel',corr=10,pid=0),event(1,'backward',7,32,34,21,cat='kernel',corr=21,pid=0)]
    parsed['CLASSES']={'Linear'};result=parsed['causal_profile'](cpu,kernels,runtime,flow,companion)
    check('old_strict95_failure_separate_from_verified_explicit_flow95',result['coverage']['old_strict_same_thread_fraction']==.6 and result['coverage']['old_strict_same_thread_gate_pass'] is False and result['coverage']['verified_direct_or_autograd_flow_fraction']==1 and result['coverage']['verified_alternative_gate_pass'] is True)
    uncertain=parsed['causal_profile'](cpu,kernels,runtime+[dict(runtime[1])],flow,companion)
    check('ambiguous_correlation_retained_in_original_denominator',uncertain['coverage']['verified_direct_or_autograd_flow_fraction']==.6 and uncertain['coverage']['verified_alternative_gate_pass'] is False)
    check('no_framework_GPU_Docker_import_or_calls','torch' not in sys.modules and 'safetensors' not in sys.modules)
    modules_used={str(Path(m.__file__).resolve()):ref(m.__file__)['sha256'] for m in tuple(sys.modules.values()) if getattr(m,'__file__',None)
        and str(Path(m.__file__).resolve()).startswith(str(ROOT)+'/') and Path(m.__file__).suffix=='.py' and Path(m.__file__).stat().st_size<2**20}
    proof_path=HERE/(STEM+'CPU-proof-v3.json')
    proof={'status':'PASS','schema':'complete_update_profile_source_observer_explicit_flow_proof_v1','checks':checks,'check_count':len(checks),
        'source':ref(__file__),'selected_snapshot':ref(snapshot),'executed_source_fork_sha256':hashlib.sha256(fork.encode()).hexdigest(),
        'whole_source_byte_inverse_exact':True,'actual_class_definitions':class_refs,
        'factory_class_route':ref(factory),'scalar_nn_stubs_only_no_model_constructed':True,'fixtures_are_scalar_source_bindings_not_training_or_rewards':True,
        'CPU':{'affinity':[46],'AS_RSS_bytes':256*2**20,'actual_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-began},
        'large_fixture_payload_data_rehash':False,'Torch_GPU_Docker_network_calls':0}
    write(proof_path,proof)
    base_path=HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-preparation-v3.json';base=r.read(base_path)
    gpu=copy.deepcopy(base)
    old_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_rank4_update1_profile_entry_v1_r1'
    old_result=r.read(old_job/'worker/result.json');profiled=old_result['per_rank'][4]['rows'][1]
    gap=profiled['instrumented_window_seconds']-profiled['step_seconds']
    cost={'decision':'Expose the current provisional mapped-hot7 complete-update bottleneck before any prefetch/fusion candidate. Old one-rank/pre-mapping profile cannot resolve current exposed waits.',
        'mapped_reference_whole_worker_seconds':406.487137596,'mapped_setup_seconds':353.529,'mapped_warmup_seconds':23.632,'mapped_update_seconds':18.208274304,
        'prior_actual_profile_receipt':ref(old_job/'receipt.json'),'prior_profile_metadata':ref(old_job/'worker/result.json'),
        'prior_rank4_complete_trace_stat_bytes':(old_job/'worker/rank4.trace.json').stat().st_size,'old_large_trace_rehashed':False,
        'prior_profile_collection_export_gap_seconds':gap,'conservative_extra_collection_export_seconds':2*gap,
        'all6_shared_CPU_export_allowance_seconds':30,'planning_total_before_safety_reserve':406.487137596+2*gap+30,
        'worker_cap_seconds':540,'queue_cap_seconds':570,'cap_is_failure_bound_not_guaranteed_completion':True,
        'root_acceptance':'Root accepted held540/570 cost rationale before execution; no GPU admission or dispatch supplied by this agent.'}
    cost_path=HERE/(STEM+'cost-decision-v3.json');write(cost_path,cost)
    failed_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_critical_profile_resume_20261008_v2'
    failure_sources={str(failed_job/name):ref(failed_job/name)['sha256'] for name in ('job.json','launch.json','receipt.json','log.txt')}
    failure_sources.update({str(HERE/(STEM+name)):ref(HERE/(STEM+name))['sha256'] for name in
        ('CPU-proof-v2.json','preparation-v2.json','manifest-preparation-v2.json','v3-source-inverse-v2.json')})
    failure_sources.update({str(p):ref(p)['sha256'] for p in (primary,chunk,recompute,factory)})
    failure_sources.update({str(p):ref(p)['sha256'] for p in (
        HERE/'sft31_host_layout_critical_profile_resume_20261008_prepare_v3_failure_v1.py',
        HERE/(STEM+'actual-CPU-launch-receipt-v3.json'),HERE/(STEM+'actual-CPU-proof-launch-v3.log'),
        HERE/(STEM+'v3-source-inverse-v1.json'))})
    small_new={**modules_used,**failure_sources,str(proof_path):ref(proof_path)['sha256'],str(cost_path):ref(cost_path)['sha256'],str(base_path):ref(base_path)['sha256']}
    for file in ('torch/profiler/profiler.py','torch/autograd/profiler.py'):
        file=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'/file;small_new[str(file)]=ref(file)['sha256']
    gpu.update(schema='held_large_SFT_current_mapped_complete_update_Kineto_v3',default_off=True,dispatch_allowed=False,
        decision=cost['decision'],source_sha256={**base['source_sha256'],**small_new},executed_source_fork_sha256=proof['executed_source_fork_sha256'],
        worker_arguments=base['worker_arguments']+['--profile','--profile-repetition','1'],
        profile_policy={'complete_update':True,'profile_ranks':list(range(6)),'warmup_repetitions':1,'measured_repetitions':1,'profile_batch_index':0,
            'scope':'Original first masked schedule batch/initial adapter/reset/220 gradients/Adam1; profile through original final sync; raw export outside original stop.',
            'record_shapes':False,'with_stack':False,'profile_memory':False,'key_averages':False,'per_rank_trace_byte_cap':512*2**20,
            'all6_trace_byte_cap':3*2**30,'per_rank_scalar_companion_byte_cap':8*2**20,'output_disk_cap_bytes':5*2**30,
            'reader_retained_event_cap':2000000,'old_strict_same_thread_coverage_target':.95,'separate_verified_flow_coverage_target':.95,
            'unmatched_and_ambiguous_events_remain_denominator':True,'no_temporal_only_source_promotion':True},
        qualification_scope='Mapped+hot7 passes the fresh ORIGINAL six-update local pilot. Global-best/earlier-selected quality equivalence remains pending; this diagnostic grants no promotion.',
        cost_decision=ref(cost_path),CPU_source_proof=ref(proof_path))
    gpu['budget'].update(worker_seconds=540,queue_seconds=570)
    template=copy.deepcopy(next(v for k,v in base['queue_templates'].items() if 'retain' in k))
    template.update(label=w.LABEL,kind='diagnostic',diagnostic_timing=True,timeout_seconds=570,
        command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(w.__file__)),
            '--run','--plan',str(w.ADMITTED),'--mode','retain','--output','{output}'],decision=cost['decision'])
    gpu['queue_templates']={w.LABEL:template};write(w.PREP,gpu)
    manifest={**template,'source_sha256':{**gpu['source_sha256'],str(w.PREP):ref(w.PREP)['sha256']}}
    write(HERE/(STEM+'manifest-preparation-v3.json'),manifest)
    cpu={'schema':'held_complete_update_profile_CPU_readout_v3','default_off':True,'dispatch_allowed':False,'operation':None,
        'reader':ref(r.__file__),'source_sha256':{**small_new,str(w.PREP):ref(w.PREP)['sha256']},
        'resources':{'CPU_threads':1,'worker_threads':1,'host_RAM_GiB':2,'AS_bytes':2*2**30,'worker_seconds':110,'queue_seconds':120},
        'phase_order':'Qualify original full operation once; pin actual qualification SHA in each later per-rank trace command. No repeated large state/reference qualification.',
        'qualification_output':str(r.QUALIFIED),'rank_outputs':[str(HERE/(STEM+f'rank{rank}-result-v3.json')) for rank in range(6)],
        'generic_single_core_queue_supported':True,'CUDA_environment':'Queue supplies empty CUDA_VISIBLE_DEVICES for GPUs[]; no prohibited environment field needed.',
        'maximum_CPU_readout_cost_seconds':7*120,'arithmetic_or_objective_change':False,'hardware_counter_claim':False}
    write(r.CPU_PREP,cpu)
    from gpu_queue import validate
    validate(manifest,verify_sources=False)
    receipt={'status':'HELD_READY','GPU_preparation':ref(w.PREP),'manifest_preparation':ref(HERE/(STEM+'manifest-preparation-v3.json')),
        'CPU_preparation':ref(r.CPU_PREP),'worker':ref(w.__file__),'reader':ref(r.__file__),'CPU_proof':ref(proof_path),'cost':ref(cost_path),
        'resource_receipt':{'affinity':[46],'math_threads':1,'AS_RSS_bytes':256*2**20,'actual_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-began},
        'GPU_enqueue_calls':0,'GPU_source_pins':len(gpu['source_sha256']),'CPU_small_source_pins':len(cpu['source_sha256']),
        'dispatch_dependency':'Root admission only after active GRPO leases release; GPUs0–5 exclusive; GPU6 excluded. Selector must pass CPU source/identity proof before any all6 retry.',
        'ROOT_GPU_closure':'prep.sources + ownprep + ownrootreview + unchanged shared validation closure; actualMF only default_off True→False and sources + actualGPUAP.'}
    write(HERE/(STEM+'source-preparation-receipt-v3.json'),receipt)
    print(json.dumps(receipt))


if __name__=='__main__':main()
