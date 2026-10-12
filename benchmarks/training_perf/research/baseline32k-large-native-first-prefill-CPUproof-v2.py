"""CPU resolved-source/private-execute proof; no model/GPU/Docker execution."""
import ast, datetime, hashlib, importlib.util, json, pathlib, subprocess, sys, tempfile, types
H=pathlib.Path(__file__).parent;P=H/'baseline32k-large-native-first-prefill-controller-v2.py'
OUT=H/'baseline32k-large-native-first-prefill-CPUproof-v2.json'

def run():
    spec=importlib.util.spec_from_file_location('private_first_prefill_controller',P);c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    support=c.support();original_label=support.execute.__globals__['label'];original_render=support.execute.__globals__['render']
    plain=subprocess.run([sys.executable,'-B',str(P)],capture_output=True,text=True,timeout=5)
    assert plain.returncode==0 and json.loads(plain.stdout)=={'default_off':True,'GPU_Docker_calls':0}
    checks=['defaultoff_noGPU_Docker']
    plan=json.loads((H/'baseline32k-large-native-placement-observer-admitted-v1.json').read_text())
    plan.update(root_authorized_once=False,dispatch_allowed=False,source_review_passed=False,queue_label=c.LABEL,
      consumer_seconds=150,parent_seconds=170,queue_seconds=180,first_prefill_probe=True,first_prefill_caps_mib=c.CAPS)
    with tempfile.TemporaryDirectory(prefix='first-prefill-CPU-') as d:
        ap=pathlib.Path(d)/'CPU_non_authority_plan.json';ap.write_text(json.dumps(plan))
        old_source,control=support.render('large',ap);new_source,new_control=c.render('large',ap)
        assert control==new_control
        inverse=new_source.replace(c.MARKER+c.BLOCK,c.MARKER,1).replace(c.QUEUE_MARKER+c.QUEUE_BLOCK,c.QUEUE_MARKER,1)
        for before,after in reversed(c.PAIRS):inverse=inverse.replace(after,before,1)
        assert inverse==old_source
        f0={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old_source).body if isinstance(n,ast.FunctionDef)}
        f1={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(new_source).body if isinstance(n,ast.FunctionDef)}
        assert [n for n in f0 if f0[n]!=f1[n]]==['queue_ingress','run']
        assert f0['prepare_durable']==f1['prepare_durable'] and f0['footprint']==f1['footprint']
        assert "'150s', '/env/venv/bin/python'" in new_source and "queued['timeout_seconds'] == 180" in new_source
        assert 'deadline = began + 170' in new_source and "'--kill-after=5s'" in new_source
        assert 'requested_lock_count=len(expected)' in new_source and 'Inherited descriptor must itself hold the requested lease' in new_source
        compile(new_source,'<actual full bounded controller>','exec',dont_inherit=True)
        checks.append('actual_full_render_inverse_only_duration_cleanup_caps_headroom_queue_guards')
        checks.append('source_storage_privatecache_ownedFD_model_worker_observer_math_routes_unchanged')
        code=c.execute_code((c.F/'keeper_controller_support_v2.py').read_text())
        assert code.co_freevars==support.execute.__code__.co_freevars==()
        captures=[]
        def factory(code_,globals_,name,defaults,closure):
            assert code_ is not support.execute.__code__ and globals_ is not support.execute.__globals__
            assert all(v is globals_[k] for k,v in support.execute.__globals__.items() if k not in ('render','label'))
            assert globals_['label']('large','pilot')==c.LABEL
            for size,mode in [('native-small','pilot'),('large','sustained900')]:
                try:globals_['label'](size,mode)
                except AssertionError:pass
                else:raise AssertionError('wrong scope accepted')
            captures.append(True)
            safe=dict(globals_,render=lambda *args:('def run(output):\n    return 73\n',control))
            return types.FunctionType(code_,safe,name,defaults,closure)
        c.types=types.SimpleNamespace(FunctionType=factory,CodeType=types.CodeType)
        assert c.run(pathlib.Path(d)/'UNCREATED_worker',ap)==73
        for field,value in [('consumer_seconds',2400),('queue_seconds',2500),('parent_seconds',171),('queue_label','OLD_LABEL'),('first_prefill_probe',False)]:
            wrong=dict(plan);wrong[field]=value;ap.write_text(json.dumps(wrong))
            try:c.run(pathlib.Path(d)/'UNCREATED_worker',ap)
            except AssertionError:pass
            else:raise AssertionError('wrongbound accepted')
        assert len(captures)==1
        checks.append('actual_private_execute_150_180_accepts_without_original2400_guard_and_rejects5_wrongplans')
        tree=ast.parse(new_source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        # Isolate ONLY declared read-only headroom metadata block for CPU execution.
        block=compile(__import__('textwrap').dedent(c.BLOCK),'<actual headroom block>','exec')
        uuids=plan['reserved_GPU_UUIDs'];headroom_plan=dict(plan)
        def call(argv,seconds):
            assert argv[0]=='nvidia-smi' and '--id='+','.join(uuids) in argv and seconds==5
            return '\n'.join(u+', '+str(c.CAPS[str(i)]+512) for i,u in enumerate(uuids))
        headroom_plan['reserved_GPU_UUIDs']=uuids;record={}
        exec(block,{'plan':headroom_plan,'call':call,'record':record,'datetime':datetime.datetime,'timezone':datetime.timezone})
        assert all(x['board_headroom_mib']==512 for x in record['allocation_headroom']['devices'].values())
        def bad_call(argv,seconds):return '\n'.join(u+', '+str(c.CAPS[str(i)]+(511 if i==0 else 512)) for i,u in enumerate(uuids))
        try:exec(block,{'plan':headroom_plan,'call':bad_call,'record':{},'datetime':datetime.datetime,'timezone':datetime.timezone})
        except AssertionError:pass
        else:raise AssertionError('insufficientheadroom accepted')
        checks.append('actual_headroom_readonly_command_512pass_511reject_noCUDAallocator_claim')
    assert support.execute.__globals__['label'] is original_label and support.execute.__globals__['render'] is original_render
    checks.append('foreign_original_execute_globals_and_code_untouched')
    return {'schema':2,'status':'PASS_CPU_SOURCE_PRIVATE_EXECUTE_ONLY','passed':True,'checks':checks,
      'controller_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),
      'original_resolved_source_sha256_for_CPU_AP':hashlib.sha256(old_source.encode()).hexdigest(),
      'new_resolved_source_sha256_for_CPU_AP':hashlib.sha256(new_source.encode()).hexdigest(),
      'qualification':{'CPU_source_inverse_private_execute':True,'actual_GPU_headroom':False,'native_first_prefill_fit':False,
       'actual_cleanup_with_shortbounds':False,'numerical_training_quality':False},
      'retained_pre_freeze_CPU_failure':'AttributeError from instrumentation facade omitting types.CodeType; fixed facade carries actual CodeType identity. Production controller unchanged.',
      'note':'Resolved-source digests depend on owned admission path. CPU plan is explicitly non-authority and actual run is replaced by inert return73. No Docker/GPU/queue action.'}

if __name__=='__main__':
    result=run();assert not OUT.exists();OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'passed':True,'checks':len(result['checks'])}))
