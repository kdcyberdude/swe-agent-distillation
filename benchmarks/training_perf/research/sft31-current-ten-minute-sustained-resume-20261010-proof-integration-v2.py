"""Bounded CPU46 descriptor/integration proof; no framework, model or GPU execution."""
import ast
import argparse
import builtins
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import threading
import time
from types import SimpleNamespace as NS, ModuleType
from contextlib import contextmanager

H=Path(__file__).resolve().parent
P='sft31-current-ten-minute-sustained-resume-20261010-'
CHECKS={}; READ_BYTES=0; GLOBAL_COVERAGE={}

def check(ok,name):
    if not ok: raise AssertionError(name)
    CHECKS[name]=True

def rejects(fn,name):
    try: fn()
    except (ValueError,RuntimeError,AssertionError): CHECKS[name]=True
    else: raise AssertionError(name)

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def globals_closed(fn):
    import dis
    fn=inspect.unwrap(fn)
    names={v.argval for v in dis.get_instructions(fn) if v.opname in ('LOAD_GLOBAL','LOAD_NAME')}
    missing=names-set(fn.__globals__)-set(vars(builtins))
    GLOBAL_COVERAGE[str(fn.__code__.co_filename)+':'+fn.__qualname__]={'referenced_globals':sorted(names),'missing':sorted(missing),
        'new_runtime_bound':('_sustained_runtime' not in names or isinstance(fn.__globals__.get('_sustained_runtime'),NS) or
                             type(fn.__globals__.get('_sustained_runtime')).__name__=='Runtime')}
    return missing

def main():
    global READ_BYTES
    started=time.perf_counter();signal.alarm(85)
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    check(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
          and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'CPU46_CVDempty_math1_AS512')
    old_open,old_io=builtins.open,io.open
    def monitored(fn):
        def wrapper(file,*args,**kwargs):
            global READ_BYTES
            mode=args[0] if args else kwargs.get('mode','r')
            if isinstance(file,(str,bytes,Path)) and 'r' in mode:
                path=Path(file).resolve()
                if H.parent in path.parents:
                    check(path.suffix in ('.py','.json','.md'), 'No_tensor_or_trace_payload_open')
                    READ_BYTES+=path.stat().st_size
                    check(READ_BYTES<=32*1024**2,'Source_metadata32MiB_read_cap')
            return fn(file,*args,**kwargs)
        return wrapper
    builtins.open,io.open=monitored(old_open),monitored(old_io)
    audit_active=[True]
    def audit(event,args):
        global READ_BYTES
        if audit_active[0] and event=='open' and isinstance(args[0],(str,bytes)) and args[1] in ('r','rb'):
            path=Path(args[0]).resolve()
            if H.parent in path.parents and path.is_file():
                check(path.suffix in ('.py','.pyc','.json','.md'),'Imported_sources_are_not_payload')
                READ_BYTES+=path.stat().st_size
                check(READ_BYTES<=32*1024**2,'Source_metadata32MiB_read_cap')
    sys.addaudithook(audit)
    try:
        sys.path.insert(0,str(H));w=load(H/(P+'worker-v2.py'),'actual_new_sustained_worker')
        c=load(H/(P+'controller-v2.py'),'actual_new_sustained_controller')
        plans={mode:json.loads((H/(P+f'preparation-{mode}-v2.json')).read_text()) for mode in ('integration','sustained')}
        selected=Path(plans['integration']['selected_worker_snapshot']).read_text()
        current=w.pristine.training_source(selected,'candidate');rendered=w.training_source(selected,'candidate')
        inverse=rendered
        additions=(("    gathered = [None] * world", "    report['sustained'] = _sustained_runtime.report()\n    gathered = [None] * world"),
          ('        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\\n")',
           '        _sustained_runtime.account(gathered, result, nominal_flops)\n        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\\n")'),
          ('\n    _layer_shard_storage_guard(args.activation_storage)\n',
           '\n    _layer_shard_storage_guard(args.activation_storage)\n    if args.profile or args.capture_attention or args.quality_inputs:\n        raise ValueError("Sustained measurement rejects profiling/capture/heldout evaluation")\n'))
        for before,after in reversed(additions): inverse=inverse.replace(after,before,1)
        for before,after in reversed(w.seams.LOOP_SEAMS): inverse=inverse.replace(after,before,1)
        check(inverse==current and hashlib.sha256(current.encode()).hexdigest()=='7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b','Whole11_seam_tensor_source_inverse')
        check('saved_gradients[f"parameter_{index}"]' not in rendered and '_sustained_complete(repetition, row)' in rendered
            and rendered.index('_sustained_complete(repetition, row)')>rendered.index('observed_optimizer_step =')
            and rendered.count('nominal_flops = sum((209.5')==1, 'Complete_update_and_original_useful_numerator_no_perstep_tensor_export')
        check(set(plans['integration']['declared_earned_field_changes'])==w.EARNED_FIELD_CHANGES,
              'Explicit_protected_earned_field_change_set')
        routers=[]
        for mode,plan in plans.items():
            r=w.build_route(plan,H/'future_runtime_only');routers.append(r)
            check(r.run.__globals__ is r.namespace and r.namespace['queued_leases'].__globals__ is r.namespace
                 and r.namespace['_sustained_runtime'] is r.runtime
                 and r.namespace['_sustained_complete'].__self__ is r.runtime
                 and r.namespace['_sustained_begin'].__self__ is r.runtime
                 and r.namespace['admission'] is w.admission,
                 mode+'_actual_run_and_lease_globals_callbacks')
            # Real source transformations, compiled nested controller/main namespaces.
            outer=r.outer_source(inspect.getsource(r.route.worker.original.run))
            main_source=r.main_source(inspect.getsource(r.route.worker.original.load_prior().main))
            for source in (outer,main_source,c.controller_source(plan)): ast.parse(source)
            check('_sustained_runtime=_sustained_runtime' in outer and '_sustained_runtime=_sustained_runtime' in main_source
                 and "'ENDPOINTS':{'candidate':512}" in outer
                 and ('signal.alarm('+str(plan['budget']['rank_seconds'])+')') in main_source,
                 mode+'_real_outer_main_nested_hook_namespaces_and_alarm')
            for name in ('raw_route_context','strict_training_step'):
                fn=inspect.unwrap(getattr(r.route.worker.base,name))
                check(fn.__globals__['_sustained_runtime'] is r.runtime and not globals_closed(fn),mode+'_real_GPU_'+name+'_globals')
            check(r.dispatch.install.__globals__['load'](w.STRICT,'x') is r.strict
                 and r.route.load(w.BINDING2,'x') is r.binding
                 and r.route.load(w.MLP_INSTALLER,'x') is r.mlp,
                 mode+'_actual_private_loader_intercepts_used_function_globals')
            for fn in (r.binding.make_scope_module,r.binding.LayerProtocol.close,r.binding.LayerProtocol.phase,
                       r.strict.Scope.set_step,r.strict.Scope.region,r.dispatch.OwnedDispatch.finish,
                       r.mlp.installation.__wrapped__,r.route.layer_shard_storage_guard,r.route.raw_training_ready):
                check(not globals_closed(fn),mode+'_resolved_global_'+fn.__qualname__)
            check(r.strict.Scope.set_step.__globals__['_sustained_runtime'] is r.runtime
                 and r.dispatch.OwnedDispatch.finish.__globals__['_sustained_runtime'] is r.runtime
                 and r.binding.LayerProtocol.close.__globals__['_sustained_runtime'] is r.runtime,
                 mode+'_runtime_identity_across_actual_strict_dispatch_protocol')
            module=r.binding.make_scope_module(NS(),{**plan['layer_sharded_binding'],'root_admitted':True,'source_review_passed':True})
            check(module['route_context'].__wrapped__.__globals__['_sustained_runtime'] is r.runtime
                 and not globals_closed(module['route_context'].__wrapped__), mode+'_real_scope_factory_runtime_cleanup_globals')
            controller_scope={**vars(c.prior.prior.prior.prior.prior.grouped.original),
                '__file__':str(H/(P+'controller-v2.py')),'PREP':w.PREPS[mode],'AP':w.APS[mode],
                'admission':w.admission,'sustained_counts':w.cohort_source.expected_counts}
            exec(compile(c.controller_source(plan),'<actual_controller_descriptor>','exec'),controller_scope)
            check(not globals_closed(controller_scope['controller']) and controller_scope['controller'].__globals__['AP']==w.APS[mode],
                 mode+'_actual_controller_compiled_callbacks_AP_namespace')
        # Execute actual argparse and all actual startup guards, including the new
        # rejected profiling/capture/evaluation policy. No imported learner body runs.
        main_ast=next(n for n in ast.parse(rendered).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        parsed=next(i for i,n in enumerate(main_ast.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='args' for t in n.targets))
        guard_end=next(i for i,n in enumerate(main_ast.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='started_utc' for t in n.targets))
        parser=compile(ast.fix_missing_locations(ast.Module(body=main_ast.body[:parsed+1],type_ignores=[])),'<actual_continuous_parser>','exec')
        guards=compile(ast.fix_missing_locations(ast.Module(body=main_ast.body[parsed+2:guard_end],type_ignores=[])),'<actual_continuous_startup>','exec')
        old_argv=list(sys.argv); old_environment={k:os.environ.get(k) for k in ('WORLD_SIZE','LOCAL_RANK','CUDA_VISIBLE_DEVICES')}
        try:
            for mode,r in zip(plans,routers):
                plan=plans[mode];admitted={**plan,'default_off':False,'dispatch_allowed':True,
                    'root_source_admission':{'source_review_passed':True,'all_qualification_held':True},
                    'layer_sharded_binding':{**plan['layer_sharded_binding'],'root_admitted':True,'source_review_passed':True}}
                observed=[];r.route.worker.ACTIVE.update(scope=NS(storage_guard=lambda value:observed.append(value)),mode='candidate',rank=0,plan=admitted)
                os.environ.update(WORLD_SIZE='6',LOCAL_RANK='0',CUDA_VISIBLE_DEVICES=','.join(plan['GPU_UUIDs']))
                sys.argv=[str(w.ENTRY),*[str(H/'future_runtime_only') if v=='{output}' else v for v in plan['worker_arguments_by_arm']['candidate']]]
                ns={'argparse':argparse,'Path':Path,'__doc__':'Actual continuous source guard','_layer_shard_storage_guard':r.route.layer_shard_storage_guard}
                exec(parser,ns);exec(guards,ns)
                check(observed==['gpu'] and ns['args'].repeats==512,mode+'_REAL_actual_PREP_argparse_all_startup_predicates')
                for change,label in (({'profile':True},'profile'),({'capture_attention':str(H/'forbidden_capture')},'capture'),
                         ({'quality_inputs':str(H/'forbidden_quality')},'quality'),({'repeats':6},'fixed6_startup')):
                    rejects(lambda change=change:exec(guards,{**ns,'args':NS(**{**vars(ns['args']),**change})}),mode+'_REAL_startup_rejects_'+label)
                r.route.worker.ACTIVE.clear()
        finally:
            sys.argv=old_argv
            for k,value in old_environment.items():
                if value is None:os.environ.pop(k,None)
                else:os.environ[k]=value
        class Values:
            def __init__(self,values):self.values=values
            def tolist(self):return self.values
        class FakeTorch:
            int64=object()
            def tensor(self,values,*,dtype,device):
                check(dtype is self.int64 and all(type(v) is int for v in values),'Actual_stop_broadcast_int64_only')
                return Values(values)
        class FakeDist:
            def broadcast(self,value,src):check(src==0,'Actual_root_src0_broadcast')
        old_clock,old_utc=w.time.perf_counter_ns,w.time.time_ns
        clock=[10**12]
        w.time.perf_counter_ns=lambda:clock[0];w.time.time_ns=lambda:1780676363000000000+clock[0]
        simulations={}
        try:
            for mode,r in zip(plans,routers):
                runtime=r.runtime;runtime.rank=0;runtime.torch=FakeTorch();runtime.dist=FakeDist();runtime.device='scalar_cuda_descriptor'
                runtime.complete(0,{'optimizer_step':1});runtime.begin({},None,plans[mode]['GPU_UUIDs'],0)
                N=6 if mode=='integration' else 15
                for step in range(1,N+1):
                    batch=runtime.batches[(step-1)%6];runtime.marker(step,(step-1)%6,batch['sha256'],'0'*64,batch['global_target_tokens'])
                    clock[0]=runtime.start_ns+step*(20 if mode=='integration' else 41)*10**9
                    row={'optimizer_step':step,'repetition':step,'batch_index':(step-1)%6,'profiled':False,
                        'batch_sha256':batch['sha256'],'global_input_tokens':batch['global_input_tokens'],
                        'global_target_tokens':batch['global_target_tokens'],'useful_model_training_flops_estimate':10**12,
                        'started_utc':(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=step*41)).isoformat(),
                        'ended_utc':(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=step*41+1)).isoformat()}
                    runtime.complete(step,row)
                    check(runtime.done is (step==N),mode+'_first_actual_finish_contract')
                report=runtime.report();check(report['updates']==N and report['controls']==N+1,mode+'_N_controls_and_boundaries')
                owner=NS(visits=[None]*(120*(N+1)),visit_index=60,gather_calls_returned=119+118*N,
                         gather_calls_started=119+118*N,begin_phase=lambda phase:None)
                protocol=r.binding.LayerProtocol.__new__(r.binding.LayerProtocol)
                protocol.owner=owner;protocol.phases=[];protocol.restores=[];protocol.closed=False;protocol.current_phase=None
                protocol.layer_calls=120*(N+1);protocol.private_VJP_calls=700*(N+1)
                protocol.device_sync_started=protocol.device_sync_returned=protocol.Work_waits_started=protocol.Work_waits_returned=0
                protocol.prepared_alias_verified=True
                for rep in range(N+1):
                    for phase in ('forward','backward'):protocol.phase(phase,rep,0 if rep==0 else (rep-1)%6)
                closure=protocol.close(True)
                check(not closure['cleanup_errors'] and closure['private_VJP_calls']==700*(N+1),mode+'_real_dynamic_phase_and_close_scalar_contract')
                protocol.closed=False;protocol.private_VJP_calls-=1
                check(bool(protocol.close(True)['cleanup_errors']),mode+'_real_dynamic_close_rejects_missing_VJP')
                class Power:
                    def interval(self,start,end):return {'seconds':(end-start)/1e9,'joules':None,'per_gpu':{},'scope':'synthetic_missing_power_unknown'}
                runtime.power=Power()
                gathered=[{'rows':[{'optimizer_step':1}]+runtime.rows,'sustained':runtime.report()} for _ in range(6)]
                result={'measured_loop':{'seconds':1,'scope':'legacy_synthetic'}}
                runtime.account(gathered,result,1124.1*10**12)
                check(result['measured_loop']['seconds']==(120 if mode=='integration' else 615)
                      and result['measured_loop']['input_tokens']==sum(x['global_input_tokens'] for x in runtime.rows)
                      and result['sustained_MFU_qualified'] is False and result['measured_loop']['joules'] is None,
                      mode+'_actual_accounting_callback_full_interval_tokens_once_and_unknown_power')
                simulations[mode]={'actual_simulated_N':N,'nanosecond_controls':N+1,'full_seconds':result['measured_loop']['seconds'],
                                   'dynamic_counts':report['counts'],'not_GPU_measurement':True}
            bad=w.Runtime(plans['sustained']);bad.rank=0;bad.torch=FakeTorch();bad.dist=FakeDist();bad.device='scalar'
            bad.begin({},None,plans['sustained']['GPU_UUIDs'],0);batch=bad.batches[0]
            row={'optimizer_step':1,'repetition':1,'batch_index':0,'profiled':False,'batch_sha256':batch['sha256'],
                 'global_input_tokens':batch['global_input_tokens'],'global_target_tokens':batch['global_target_tokens'],
                 'useful_model_training_flops_estimate':1.}
            clock[0]=bad.start_ns+901*10**9
            rejects(lambda:bad.complete(1,row),'Actual900s_failure_cannot_become_success')
        finally:w.time.perf_counter_ns,w.time.time_ns=old_clock,old_utc
        # Construct the REAL recompiled strict.Scope using the current c98 body and scalar flag backend.
        cp=H/'sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py'
        candidate_source=cp.read_text();tree=ast.parse(candidate_source)
        body=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_ReplicaBackwardBody')
        class Flags:
            def __init__(self):self.d=False;self.w=False;self.backends=NS(cuda=NS(matmul=NS(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)))
            def are_deterministic_algorithms_enabled(self):return self.d
            def is_deterministic_algorithms_warn_only_enabled(self):return self.w
            def use_deterministic_algorithms(self,d,warn_only=False):self.d=d;self.w=warn_only
        torch=Flags();ns={'torch':torch,'once_differentiable':lambda fn:fn,'QUERY_CHUNK':1024,
                        'BACKWARD_QUERY_HEAD_CHUNK':32,'kernel':NS(),'_return_gradients':lambda *args:args}
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(cp),'exec'),ns)
        private=NS(**{**ns,'_ReleasedInputsBackward':ns['_ReplicaBackwardBody'],'__file__':str(H.parents[2]/'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py')})
        r=routers[0];scope=r.strict.Scope(private,torch,0,'candidate')
        nested=inspect.getclosurevars(scope.installed).nonlocals['candidate']
        check(not globals_closed(nested) and nested.__globals__['_strict_attention_backward_region'].__self__ is scope,
              'REAL_strict_constructor_compiled_candidate_globals_and_region_binding')
        scope.counts={'warmup':120,'productive':720};scope.region_returns=840;scope.backward_calls=scope.backward_returns=420
        # Actual strict marker after warmup, using real runtime in a fresh monotonic descriptor state.
        runtime=r.runtime;runtime.done=False;runtime.completed_updates=0;scope.step={'repetition':0};scope.counts={'warmup':120,'productive':0}
        batch=runtime.batches[0];scope.set_step(1,0,batch['sha256'],'0'*64,batch['global_target_tokens'])
        with scope.region():pass
        check(scope.counts['productive']==1 and r.strict.flags(torch)==[False]*5,'REAL_strict_marker_and_region_restore_uses_new_runtime')
        scope.counts={'warmup':120,'productive':720};scope.region_returns=840;scope.backward_calls=scope.backward_returns=420
        check(scope.finish(True)['class_backward_restored'],'REAL_recompiled_strict_constructor_restores_owned_method')
        runtime.completed_updates=6
        gpu=r.route.worker.base
        # Execute the actual transformed entry marker and outer strict cleanup, using
        # the REAL new strict Scope/dispatch; unchanged raw producer is a scalar stub.
        scope=r.strict.Scope(private,torch,0,'candidate');scope.counts={'warmup':120,'productive':0}
        runtime.completed_updates=0;runtime.initial_sha='0'*64
        gpu.ACTIVE.update(scalar_descriptor=True);gpu.STRICT_SCOPES.append(scope)
        gpu.strict_training_step(1,0,batch['sha256'],'0'*64,batch['global_target_tokens'])
        check(scope.step['repetition']==1,'REAL_transformed_GPU_entry_marker_calls_new_strict_scope')
        runtime.completed_updates=6
        scope.counts={'warmup':120,'productive':720};scope.region_returns=840;scope.backward_calls=scope.backward_returns=420
        def native_backward(*args):return None
        Native=type('ScalarUnchangedNative',(),{'backward':staticmethod(native_backward)})
        native=NS(NAME='scalar_registry',tiled_attention_forward=lambda:None,_ReleasedInputsBackward=Native)
        private.tiled_attention_forward=lambda:None
        class Registry(dict):
            def register(self,name,value):self[name]=value
        registry=Registry({native.NAME:private.tiled_attention_forward})
        owner=r.dispatch.OwnedDispatch(native,private,torch,registry,r.strict,0,'candidate')
        owner.strict=scope;owner.native_backward=native_backward;owner.register_attempted=True
        @contextmanager
        def producer(*args):yield
        old_producer,old_write=gpu._original_raw_route_context,gpu.write
        actual_receipts=[]
        gpu._original_raw_route_context=producer;gpu.write=lambda path,value:actual_receipts.append(value)
        gpu.STRICT_SCOPES[:]=[owner]
        try:
            with gpu.raw_route_context(None,H/'no_created_output',0,'candidate',plans['integration']):pass
        finally:gpu._original_raw_route_context, gpu.write=old_producer,old_write;gpu.ACTIVE.clear()
        check(actual_receipts[0]['training_updates_expected']==6
              and actual_receipts[0]['completed_update1_export'] is True
              and actual_receipts[0]['strict_scopes'][0]['registry_restored'] is True
              and registry[native.NAME] is native.tiled_attention_forward,
              'REAL_dispatch_and_entry_cleanup_dynamic_N_restore_and_receipt')
        module=r.binding.make_scope_module(NS(),{**plans['integration']['layer_sharded_binding'],'root_admitted':True,'source_review_passed':True})
        actual_scope=module['RawTrainingScope']; old_audit,old_close=actual_scope.audit_raw,actual_scope.close
        actual_scope.audit_raw=lambda self:None;actual_scope.close=lambda self:None
        binding_records=[]
        try:
            with module['route_context'](None,H/'no_created_output',0,'candidate',plans['integration'],lambda p,v:binding_records.append(v)):pass
        finally:actual_scope.audit_raw,actual_scope.close=old_audit,old_close
        check(binding_records[0]['completed'] and binding_records[0]['actual_training_updates']==6,
              'REAL_factory_context_executes_new_runtime_N_receipt_and_secondary_handler')
        # Execute the new MLP receipt seam after real sixty-instance installation/restoration.
        original=r.mlp.candidate.ORIGINAL.read_text();tree=ast.parse(original)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RecomputedMLP')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
        scalar={'torch':NS(is_grad_enabled=lambda:False,cat=lambda pieces,dim:sum(pieces,())),'__name__':'scalar_original_MLP'}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(r.mlp.candidate.ORIGINAL),'exec'),scalar)
        FakeMLP=type('RecomputedMLP',(),{'forward':scalar['forward']})
        layers=[]
        for _ in range(60):
            mlp=FakeMLP();mlp._original_forward=lambda self,part:part.values
            layers.append(NS(mlp=mlp,gradient_checkpointing=True,_gradient_checkpointing_func=object()))
        chunk=ModuleType('qat_chunked_activations_policy_v1');chunk.TOKEN_CHUNK=1024
        previous_chunk=sys.modules.get(chunk.__name__);sys.modules[chunk.__name__]=chunk
        class Input:
            requires_grad=True
            values=(1,2,3)
            def split(self,chunk,dim):return [self]
        mlp_records=[]
        try:
            with r.mlp.installation(H/'no_created_output',0,'candidate',
                     {**plans['integration'],'inner_mlp_replay':{**plans['integration']['inner_mlp_replay'],'root_admitted':True}},
                     lambda p,v:mlp_records.append(v)) as install:
                install(NS(text_model=NS(layers=layers)))
                check(layers[0].mlp.forward(Input())==(1,2,3),'REAL_private_MLP_forward_namespace_executes_same_original_function')
        finally:
            if previous_chunk is None:sys.modules.pop(chunk.__name__,None)
            else:sys.modules[chunk.__name__]=previous_chunk
        check(mlp_records[0]['stats']['installed_MLPs']==60 and mlp_records[0]['stats']['MLP_instance_forwards_restored']
              and mlp_records[0]['stats']['expected_total_private_VJP_calls']==4900
              and mlp_records[0]['stats']['expected_outer_layer_entries']==840,
              'REAL_dynamic_MLP_installation_cleanup_count_seam')
        # Actual integration helper with measurement timestamps, then unavailable coverage stays unknown.
        sampler=w.PowerSampler.__new__(w.PowerSampler);sampler.lock=threading.Lock();sampler.errors=[]
        start_ns=10**12;end_ns=start_ns+2*10**9
        sampler.samples={u:[(start_ns+i*500000000,100.,start_ns+i*500000000-1,start_ns+i*500000000+1) for i in range(-1,6)] for u in plans['integration']['GPU_UUIDs']}
        power=sampler.interval(start_ns,end_ns)
        check(power['joules']==1200. and power['seconds']==2. and all(v['coverage_fraction']==1. for v in power['per_gpu'].values()),'Actual_energy_helper_uses_matching_bracketed_interval')
        sampler.samples[plans['integration']['GPU_UUIDs'][0]]=[(end_ns+1,100.,end_ns,end_ns+2)]
        power=sampler.interval(start_ns,end_ns)
        check(power['joules'] is None and power['per_gpu'][plans['integration']['GPU_UUIDs'][0]]['joules'] is None,'Missing_board_coverage_stays_unknown')
        check(not any(n=='torch' or n.startswith(('torch.','triton','numpy','transformers','safetensors')) for n in sys.modules),'No_framework_imports')
        result={'schema':'sft31_sustained_executable_source_integration_proof_v2','passed':True,'source_only':True,
            'checks':len(CHECKS),'gates':CHECKS,'compiled_functions_global_coverage':GLOBAL_COVERAGE,'simulations':simulations,'rendered_training_source_sha256':hashlib.sha256(rendered.encode()).hexdigest(),
            'original_rendered_source_sha256':hashlib.sha256(current.encode()).hexdigest(),
            'worker_sha256':hashlib.sha256((H/(P+'worker-v2.py')).read_bytes()).hexdigest(),
            'controller_sha256':hashlib.sha256((H/(P+'controller-v2.py')).read_bytes()).hexdigest(),
            'elapsed_seconds':time.perf_counter()-started,'source_metadata_open_bytes_upper_bound':READ_BYTES,'max_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'actual_admission_executed':False,'GPU_calls':0,'framework_imports':0,'tensor_payload_reads':0,
            'qualification':{k:False for k in ('numerical','pilot','performance','broader_quality','sustained_MFU','time_to_equivalent_quality','hardware_limit')}}
        (H/(P+'proof-integration-v2.json')).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        print(json.dumps({k:result[k] for k in ('passed','checks','elapsed_seconds','source_metadata_open_bytes_upper_bound','rendered_training_source_sha256')}))
    finally:audit_active[0]=False;builtins.open,io.open=old_open,old_io;signal.alarm(0)

if __name__=='__main__':main()
