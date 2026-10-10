"""Bounded source-only joint reader seams; every actual output is unwritable."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,signal,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,ModuleType,SimpleNamespace
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-replay-combined-resume-20261011-'
OUTPUT=H/(P+'reader-proof-v1.json');PREPARATION=H/(P+'reader-source-preparation-v1.json')
def load(path,name):
    m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def record_pin(path,value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':')).encode();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError,TypeError):return True
    raise AssertionError('Invalid source control accepted')
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/Arm_A_reader_no_bytecode_'+str(os.getpid());tempfile.tempdir='/tmp'
    temporary=[];reads={};served=[0];cache={};original_open=Path.open;oldtemp=tempfile.TemporaryDirectory
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'All reserved actual writes blocked';return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md') and path.stat().st_size<=2<<20
        assert not any(word in path.name for word in ('reader-failure','reader-root-review','reader-source-closure','reader-runtime-closure','reader-finite-','actual-finite-closure','actual-runtime-closure','actual-source-closure')),'No actual artifact reads'
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        p=path.resolve()
        if mode not in ('r','rb') or not p.is_relative_to(H) or p.suffix not in ('.py','.json','.md'):return original_open(path,mode,buffering,encoding,errors,newline)
        st=p.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if str(p) not in cache:
            with original_open(p,'rb') as stream:raw=stream.read()
            cache[str(p)]=(identity,raw)
        else:
            previous,raw=cache[str(p)];assert previous==identity,'Frozen source changed';served[0]+=len(raw)
        return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf-8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    try:
        wrapper=load(H/(P+'reader-v1.py'),'held_Arm_A_reader');reader,provider=wrapper.load()
        captured=[];oldexec=reader.exec if hasattr(reader,'exec') else builtins.exec
        def execution(code,namespace,locals=None):
            if code.co_filename.endswith(':whole_Adam6_finite_inverse'):captured.append(code)
            return oldexec(code,namespace,locals)
        # Source compilation is captured without altering the final composed runtime callbacks.
        oldcompile=reader.compile;source_cap=[]
        def compile_(source,filename,*args,**kwargs):source_cap.append((filename,source));return oldcompile(source,filename,*args,**kwargs)
        reader.compile=compile_;runtime,helpers,_,controller,worker=reader.bind()
        finite=next(s for f,s in source_cap if f.endswith(':whole_Adam6_finite_inverse'))
        inherited=json.loads((H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-preparation-v6.json').read_bytes())
        assert hashlib.sha256(finite.encode()).hexdigest()==inherited['unchanged_finite_source_sha256'] and reader.COST==inherited['future_cost']
        current=json.loads(Path(wrapper.PREP['path']).read_bytes());prior=json.loads(Path(wrapper.PRIOR_PREP['path']).read_bytes())
        class SourceMeta:
            def read(self,path,expected=None):
                raw=path.read_bytes()
                if expected:assert hashlib.sha256(raw).hexdigest()==expected['sha256']
                return json.loads(raw)
            def pinned(self,ref):assert pin(Path(ref['path']))==ref;return self.read(Path(ref['path']))
        assert wrapper.prepared_workload(SourceMeta(),reader)==current
        protected=[]
        for key in ('original_corpus','budget','checkpoint_identity','inner_mlp_replay','strict_attention_backward','resource_proposal','expected_cache_counts'):
            class Wrong(SourceMeta):
                def pinned(self,ref):value=super().pinned(ref);value[key]={};return value
            rejects(lambda:wrapper.prepared_workload(Wrong(),reader));protected.append(key)
        root_source=dict(source_review_passed=True,all_qualification_held=True,admission_helper=wrapper.ROOT_HELPER,
            reviewed_source_sha256=deepcopy(current['source_sha256']),**{k:deepcopy(current[k]) for k in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites')})
        source_ref=record_pin(H/(P+'root-source-review-v1.json'),root_source)
        plan=deepcopy(current);plan.update(default_off=False,dispatch_allowed=True,hold_reason=None)
        for key in ('hardware_aware_placement','gate_up_base_cache'):plan[key].update(root_admitted=True,source_review_passed=True)
        plan['root_source_admission']={**source_ref,**{k:deepcopy(current[k]) for k in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites')}}
        plan['source_sha256']={**current['source_sha256'],wrapper.PREP['path']:wrapper.PREP['sha256'],source_ref['path']:source_ref['sha256']}
        ap_ref=record_pin(H/(P+'admitted-integration-v1.json'),plan);manifest={'source_sha256':{**plan['source_sha256'],ap_ref['path']:ap_ref['sha256']}}
        mf_ref=record_pin(H/(P+'queue-manifest-integration-v1.json'),manifest)
        admission=dict(passed=True,AP=ap_ref,MF=mf_ref,review=source_ref,mode='integration',actual_productive_updates_required=6,source_files=659)
        admission_ref=record_pin(H/(P+'root-actual-admission-v1.json'),admission)
        contract={k:True for k in wrapper.REQUIRED_KEYS};contract.update(GPU_AP=ap_ref,GPU_MF=mf_ref,GPU_source_admission=admission_ref,
            reader=pin(H/(P+'reader-v1.py')),cost=reader.COST,job_label=reader.JOB_LABEL,lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,
            root_admission_helper=wrapper.ROOT_HELPER,placement_prerequisites=current['placement_prerequisites'],gate_up_cache_prerequisites=current['gate_up_cache_prerequisites'])
        class RAMMeta:
            def __init__(self):self.calls=[]
            def pinned(self,ref):
                self.calls.append(ref)
                if ref==contract['reader']:return {}
                if ref==wrapper.PREP:return deepcopy(current)
                if ref==admission_ref:return deepcopy(admission)
                assert ref in (wrapper.LEASE,wrapper.STATE,wrapper.ROOT_HELPER);return {}
            def read(self,path,expected=None):assert str(path)==wrapper.PRIOR_PREP['path'];return deepcopy(prior)
        missing=[]
        for key in wrapper.REQUIRED_KEYS:
            meta=RAMMeta();rejects(lambda key=key:wrapper.root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert not meta.calls;missing.append(key)
        wrapper.root_review_contract(contract,RAMMeta());wrapper.source_admission_gate(RAMMeta(),contract,plan,manifest,root_source,reader)
        omissions=[]
        mandatory=json.loads((H/(P+'combined-independent-source-review-v1.json')).read_bytes())['mandatory_provider_paths']
        for path in mandatory+[str(H/(P+'candidate-v1.py'))]:
            bad=deepcopy(root_source);bad['reviewed_source_sha256'].pop(path);rejects(lambda:wrapper.source_admission_gate(RAMMeta(),contract,plan,manifest,bad,reader));omissions.append(path)
        rows_by_rank=[];row_negatives=0;controller_negatives=0
        placement,module,policy=reader._placement,reader._policy_module,reader._policy
        result=dict(assignment='hardware_aware_fixed_policy',example_order=policy['batches'][0]['order_by_rank'],placement_orders_by_batch=[b['order_by_rank'] for b in policy['batches']],placement_policy_sha256=module.prior.POLICY_SHA256,numerical_cohort=wrapper.COHORT)
        reference=dict(assignment='original',example_order=list(range(6)))
        placement.placement_result(result,plan,reference,module,policy)
        for rank in range(6):
            rows=[]
            for repetition in range(7):
                index=0 if repetition==0 else repetition-1;b=current['original_corpus']['batches'][index];w=module.witness(policy,index,rank)
                rows.append(dict(repetition=repetition,optimizer_step=max(1,repetition),warmup=repetition==0,profiled=False,batch_index=index,
                    batch_sha256=b['sha256'],global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens'],global_loss_contribution=1.,
                    adapter_grad_norm=1.,nonzero_lora_a_gradient_count=0 if repetition<=1 else 1,root_complete_nanoseconds=repetition*10**9,
                    root_complete_seconds=float(repetition),placement_witness=w,input_tokens=w['input_tokens'],target_tokens=w['target_tokens']))
            runtime.trajectory({'rows':rows},plan,6,rank);rows_by_rank.append(rows)
            report=dict(rank=rank,rows=rows);assert controller['selected_lengths'](report,rank,plan,policy)==[r['input_tokens'] for r in rows]
            for rep in range(7):
                bad=deepcopy(report);bad['rows'][rep]['placement_witness']['rank']=(rank+1)%6
                rejects(lambda:controller['selected_lengths'](bad,rank,plan,policy));controller_negatives+=1
            for key in ('rank','original_example_index','instance_id','input_ids_sha256','supervised_positions_sha256','loss_start','numerical_cohort'):
                bad=deepcopy(rows);bad[1]['placement_witness'][key]=None;rejects(lambda:runtime.trajectory({'rows':bad},plan,6,rank));row_negatives+=1
        # The actual controller's only length lookup uses all42 selected witnesses.
        frozen_contract=json.loads((H/(P+'reader-preparation-v1.json')).read_bytes())
        volumes=[sum(controller['packed_volume'](T) for T in controller['selected_lengths']({'rank':r,'rows':rows},r,plan,policy)) for r,rows in enumerate(rows_by_rank)]
        assert volumes==frozen_contract['runtime_contract']['forward_and_backward_packed_elements_by_rank']
        cache_counts=worker.cache_counts(6);assert cache_counts==frozen_contract['runtime_contract']['cache']
        stats=dict(hits=1680,misses=1680,actual_equal_checks=3360,roles=['gate_proj','up_proj'],peak_bytes=11333468160,input_peak_bytes=1259274240,
            bytes=0,input_bytes=0,unconsumed_retired=0,blocked=False,failures=[],fit_qualified=False,performance_qualified=False)
        reuse=dict(cached_pairs=840,cached_equal_checks=1680,native_logical_slices_avoided=1680,logical_slice_calls=1680,full_group_GEMMs=840,sibling_hits=840,
            source_guard_failures=0,input_guard_misses=0,methods_restored=True,retained_cache_empty_after_close=True,new_VJP_arithmetic=False)
        raw=[dict(stats=dict(layer_protocol=dict(gate_up_base_cache=deepcopy(stats)))) for _ in range(6)];groups=[deepcopy(reuse) for _ in range(6)]
        worker.read=lambda p:{'stats':{'reuse':groups[int(p.name.split('rank')[1].split('.')[0])]}}
        try:
            controller['verify_cache'](Path('/RAM_no_actual'),plan,raw,6)
            cache_negatives=[]
            for key,value in [('actual_equal_checks',3359),('hits',1679),('bytes',1),('input_bytes',1),('unconsumed_retired',1),('blocked',True),('failures',['failed']),('peak_bytes',11333468161)]:
                bad=deepcopy(raw);bad[0]['stats']['layer_protocol']['gate_up_base_cache'][key]=value;rejects(lambda:controller['verify_cache'](Path('/RAM_no_actual'),plan,bad,6));cache_negatives.append(key)
        finally:del worker.read
        # Actual TP close predicates consume clocks nested under measured_loop.board_energy.
        close_node=definition(reader._placement_runtime_source,'close');nodes=close_node.body
        start=next(i for i,n in enumerate(nodes) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='energy' for t in n.targets))
        end=next(i for i,n in enumerate(nodes[start+1:],start+1) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='work' for t in n.targets))
        energy_code=compile(ast.Module(body=nodes[start:end],type_ignores=[]),'<actual_nested_productive_energy_predicates>','exec')
        energy=dict(start_monotonic_ns=1000000000,end_monotonic_ns=41000000000,seconds=40.,max_gap_seconds=2.,
            per_gpu={u:dict(joules=10000.,coverage_fraction=1.) for u in plan['GPU_UUIDs']},sample_counts={u:90 for u in plan['GPU_UUIDs']},joules=60000.)
        ns=dict(require=wrapper.require,result={'measured_loop':{'board_energy':energy}},plan=plan,start=10**9,end=41*10**9,seconds=40.)
        exec(energy_code,ns)
        energy_negatives=[]
        for key,value in [('start_monotonic_ns',2*10**9),('end_monotonic_ns',42*10**9),('seconds',39.),('joules',1.)]:
            old=energy[key];energy[key]=value;rejects(lambda:exec(energy_code,ns));energy[key]=old;energy_negatives.append(key)
        outer_close=definition(reader._composed_source,'close')
        c0_guard=next(n for n in outer_close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
            and any(isinstance(a,ast.Constant) and a.value=='Actual successful C0 before current/archive phase' for a in n.value.args))
        c0_code=compile(ast.Module(body=[c0_guard],type_ignores=[]),'<actual_successful_C0_predicate_before_source_archive>','exec')
        receipt=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
        exec(c0_code,dict(require=wrapper.require,receipt=receipt));c0_negatives=[]
        for key,value in [('exit_code',1),('reason','failed'),('timed_out',True),('resource_violation',{'RAM':True})]:
            bad={**receipt,key:value};rejects(lambda:exec(c0_code,dict(require=wrapper.require,receipt=bad)));c0_negatives.append(key)
        # The real private close wrapper restores absent and preexisting callbacks on a late delegated failure.
        def cell(value):return (lambda:value).__closure__[0]
        restore_controls=[]
        for preexisting in (False,True):
            probe=SimpleNamespace()
            if preexisting:probe.read,probe.write=object(),object()
            original={k:getattr(probe,k,None) for k in ('read','write')}
            def late(*args):probe.read,probe.write=object(),object();raise ValueError('late_control_failure')
            closure=tuple(cell(late) if name=='old_close' else value for name,value in zip(reader.close.__code__.co_freevars,reader.close.__closure__))
            actual_close=FunctionType(reader.close.__code__,reader.close.__globals__,argdefs=reader.close.__defaults__,closure=closure)
            rejects(lambda:actual_close(None,None,None,None,probe,None,None))
            assert all((getattr(probe,k) is original[k]) if preexisting else not hasattr(probe,k) for k in original)
            restore_controls.append(dict(preexisting=preexisting,restored=True))
        # Execute real entry main code with a temporary permit, requiring14 keys before bind.
        with tempfile.TemporaryDirectory(prefix='Arm_A_reader_entry_') as directory:
            root=Path(directory);review_path=root/'review.json';seen=[]
            namespace={**vars(reader),'ROOT_REVIEW':review_path,**{k:root/k for k in ('SOURCE','OUTPUT','FINITE_GATE','FINITE')},
                'os':SimpleNamespace(sched_getaffinity=lambda _:{46},environ=os.environ),'resource':SimpleNamespace(RLIMIT_AS=0,setrlimit=lambda *_:None),
                'signal':SimpleNamespace(SIGALRM=0,signal=lambda *_:None,alarm=lambda *_:None)}
            actual_entry=reader._entry_contract
            def entry(path):actual_entry(path);namespace['_entry_review_pin']=reader._entry_review_pin;seen.append('complete14_prebind')
            class EntryMeta(RAMMeta):
                def read(self,path,expected=None):assert path==review_path;assert record_pin(path,contract)==expected;seen.append('review');return contract
            def bind():seen.append('bind');return SimpleNamespace(Metadata=EntryMeta),None,None,None,None
            def stop(*_):seen.append('before_close');raise ValueError('source_only_pre_close_sentinel')
            namespace.update(_entry_contract=entry,bind=bind,close=stop)
            actual_main=FunctionType(reader.main.__code__,namespace,argdefs=reader.main.__defaults__)
            previous=sys.argv;sys.argv=['source_only','--run','--root-runtime-review',str(review_path)]
            try:
                for key in wrapper.REQUIRED_KEYS:
                    seen.clear();review_path.write_bytes(json.dumps({k:v for k,v in contract.items() if k!=key},sort_keys=True,separators=(',',':')).encode())
                    rejects(actual_main);assert not seen,'Missing root keys reached provider bind'
                review_path.write_bytes(json.dumps(contract,sort_keys=True,separators=(',',':')).encode());seen.clear();rejects(actual_main)
                assert seen==['complete14_prebind','bind','review','before_close'],seen
            finally:sys.argv=previous
            # Physical wrapper uses exactly that actual main and writes only a temp failure.
            def execution(code,globals,locals=None):
                builtins.exec(code,globals,locals)
                if code.co_filename.endswith(':whole_retained_failure_wrapper_inverse'):globals.update(H=root,FAILURE=root/'failure.json',load=lambda:SimpleNamespace(main=actual_main))
            previous=sys.argv;sys.argv=[str(H/(P+'reader-v1.py')),'--run','--root-runtime-review',str(review_path)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):rejects(lambda:exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_Arm_A_reader','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py')),exec=execution)))
            finally:sys.argv=previous
            assert json.loads((root/'failure.json').read_bytes())['exception']=='source_only_pre_close_sentinel'
        export_path=H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-proof-v7.py'
        exported_source=export_path.read_text();assert pin(export_path)['sha256']=='d12a5e64262c04508267cc33ab6c675a7bec0e248aece41ed617f7d61dfb26ef'
        exported=wrapper.change(ast.get_source_segment(exported_source,definition(exported_source,'export_controls')),[
            ('actual-finite-gate-v7.json','reader-finite-gate-v1.json'),('actual-finite-closure-v7.json','reader-finite-closure-v1.json'),('actual-reader-failure-v7.json','reader-failure-v1.json')])
        scope={**globals(),'failure_source':lambda w,p:w.failure_source(p)};exec(compile(exported,'<exact_export_controls_name_inverse>','exec'),scope);export_results=scope['export_controls'](wrapper,reader,provider)
        previous=sys.argv;sys.argv=['source_only_default_off']
        try:
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py'))))
            assert json.loads(stream.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
        finally:sys.argv=previous
        assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in reader._placement_runtime_source
        assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in reader._placement_runtime_source
        gates=dict(actual_joint_provider_bind=True,only_five_protected_fields_earned=True,all14_keys_before_bind=True,complete657_source_map_659AP_660MF=True,
            all42_policy_trajectory_witnesses=True,all42_selected_controller_lengths=True,actual_cache_equality_count_and_retirement_validator=True,
            canonical_TP5_per_rank_initial_state_map_preserved=True,nested_productive_energy_clock_predicates=True,unchanged_single_Adam6_finite_body=True,
            physical_main_and_defaultoff_isolated=True,tiny_gate_before_large_export_and_failure_retention=True,actual_C0_success_guard_preserved=True,
            private_callbacks_restored_after_late_failure=True,no_actual_artifacts_or_qualification=True)
        result=dict(schema='held_Arm_A_original6_reader_source_preparation_v1',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
            reader=pin(H/(P+'reader-v1.py')),proof=pin(Path(__file__)),guide=pin(H/(P+'reader-source-preparation-v1.md')),gates=gates,
            contract=pin(H/(P+'reader-preparation-v1.json')),GPU_PREP=wrapper.PREP,root_admission_helper=wrapper.ROOT_HELPER,
            independent_helper_review=pin(H/(P+'independent-root-admission-review-v1.json')),
            future_command=frozen_contract['future_command'],future_cost=reader.COST,required_root_preflight_keys=sorted(wrapper.REQUIRED_KEYS),
            future_outputs={k:str(getattr(reader,k)) for k in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')},future_failure=str(H/(P+'reader-failure-v1.json')),
            future_root_review_skeleton={**contract,**{k:None for k in ('GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0','leases_released')}},
            protected_negative_controls=protected,missing_root_key_controls=missing,omitted_provider_controls=omissions,row_negative_controls=row_negatives,
            selected_length_negative_controls=controller_negatives,cache_negative_controls=cache_negatives,energy_negative_controls=energy_negatives,
            C0_negative_controls=c0_negatives,callback_restoration_controls=restore_controls,
            selected_volumes=volumes,expected_counts=reader.training_counts(6),expected_cache_counts=cache_counts,unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),
            export_controls=export_results,physical_entry=dict(executed=True,complete14keys_prebind=True,temp_failure_only=True,actual_phase_calls=0),
            actual_job_runtime_archive_trace_state_tensor_bytes=0,actual_finite_passes=0,GPU_calls=0,framework_imports=0,all_qualification_held=True,
            scope='Source/contract controls only; synthetic AP/MF/admission bodies are exact RAM descriptors, not actual admission. Cache lifetime/native VJP and compiler marker proofs reused unchanged from frozen Arm A source/independent proofs. C0exit0 mandatory; no recovery exemption.',
            reused_source_review=pin(H/(P+'combined-independent-source-review-v1.json')),created_utc=datetime.now(timezone.utc).isoformat(),
            resources=dict(CPU=44,RAM_hard_bytes=1<<30,wall_hard_seconds=120,source_metadata_cap=32<<20,physical_source_metadata_bytes=sum(reads.values()),source_cache_bytes_served=served[0],wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        assert not OUTPUT.exists() and not PREPARATION.exists();body=json.dumps(result,indent=2,allow_nan=False)+'\n';OUTPUT.write_text(body);PREPARATION.write_text(body)
        print(json.dumps(dict(passed=True,gates=len(gates),receipt=pin(OUTPUT),resources=result['resources'])))
    finally:Path.open=original_open;tempfile.TemporaryDirectory=oldtemp;signal.alarm(0)
if __name__=='__main__':main()
