"""CPU execution of full-context installed wrappers with duck-array native core."""
import builtins, contextvars, functools, hashlib, importlib.util, json, pathlib, resource, time, types
import numpy as np
H=pathlib.Path(__file__).parent
SITE=pathlib.Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages')
B=H.parents[1]/'results/training_perf'
OUT=H/'baseline32k-E2B-selective-tail-binding-CPUproof-v1.json'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def run():
    start=time.monotonic();checks=[]
    binder=load('private_binding',H/'baseline32k-E2B-selective-tail-binding-candidate-v1.py')
    proto_path=H/'baseline32k-E2B-selective-tail-candidate-v1.py'
    proto=load('private_prototype',proto_path);proto.__file_bytes__=proto_path.read_bytes()
    paths={'model':B/'unsloth-large-package-source-v1/transformers/models/gemma4/modeling_gemma4.py',
      'safety':SITE/'unsloth_zoo/temporary_patches/gemma4.py','merge':SITE/'transformers/utils/generic.py',
      'capture':SITE/'transformers/utils/output_capturing.py','doc':SITE/'transformers/utils/auto_docstring.py'}
    sources={k:p.read_text() for k,p in paths.items()}
    # read_text normalizes CRLF; pins must describe original installed bytes.
    sources={k:p.read_bytes().decode() for k,p in paths.items()}
    codes={k:compile(t,'<actual full '+k+'>','exec',dont_inherit=True) for k,t in sources.items()}
    def code(source,path):return binder.nested(codes[source],path)
    force_events=[];layer_events=[];native_error=[None]
    base=lambda function,*a,**kw:function(*a)
    ckpt=types.SimpleNamespace()
    torchshim=types.SimpleNamespace(utils=types.SimpleNamespace(checkpoint=ckpt))
    def safe_import(name,*a,**kw):
        if name=='torch.utils.checkpoint':return torchshim
        assert not name.startswith(('torch','transformers','unsloth'))
        return builtins.__import__(name,*a,**kw)
    builtin_scope=dict(vars(builtins));builtin_scope['__import__']=safe_import
    force_globals={'__builtins__':builtin_scope,'_gemma4_model_has_kv_sharing':lambda model:True,
                   '_resolve_pristine_checkpoint':lambda module:base}
    force=types.FunctionType(code('safety',('_gemma4_force_nonreentrant_checkpointing',)),force_globals)
    safety_globals={'__builtins__':vars(builtins),'_gemma4_force_nonreentrant_checkpointing':force,
      '_gemma4_attach_shared_kv_carrier':lambda model:force_events.append('attach'),
      '_gemma4_clear_shared_kv_carrier':lambda model:force_events.append('clear'),
      '_gemma4_carrier_overlap_unsafe':lambda model:False,'_arm_carrier_outstanding_marker':lambda *a:None,
      'torch':types.SimpleNamespace(is_grad_enabled=lambda:True)}
    factory=types.FunctionType(code('safety',('_make_kv_shared_use_cache_false_safe_forward',)),safety_globals)
    merge_globals={'__builtins__':vars(builtins),'wraps':functools.wraps,
                   'logger':types.SimpleNamespace(warning_once=lambda message:None)}
    merge=types.FunctionType(code('merge',('merge_with_config_defaults',)),merge_globals)
    collector=contextvars.ContextVar('mock_collect')
    capture_globals={'__builtins__':vars(builtins),'wraps':functools.wraps,
      '_CAN_RECORD_REGISTRY':{},'_active_collector':collector,'maybe_install_capturing_hooks':lambda model:None}
    capture=types.FunctionType(code('capture',('capture_outputs',)),capture_globals,argdefs=(None,))
    capture.__kwdefaults__={'tie_last_hidden_states':True}
    core_globals={'__builtins__':vars(builtins),'Gemma4TextModelOutputWithPast':lambda **kw:types.SimpleNamespace(**kw)}
    core=types.FunctionType(code('model',('Gemma4TextModel','forward')),core_globals,argdefs=(None,)*7)
    captured=capture(core);merged=merge(captured);safe=factory(merged,False)
    assert not hasattr(safe,'__wrapped__');checks.append('actual_safety_wrapper_has_no_wrapped')
    class Layer:
        gradient_checkpointing=True
        def __init__(self,i):self.i=i;self._gradient_checkpointing_func=functools.partial(base,use_reentrant=False)
        def __call__(self,h,ple,**kw):
            if self.i==15 and native_error[0] is not None:raise native_error[0]
            layer_events.append((self.i,h.shape[1],kw['position_ids'].copy(),id(kw['shared_kv_states'])))
            if self.i in (13,14):kw['shared_kv_states'][self.i]=h
            return h+(self.i+1)*.001
    class Model:
        forward=safe
        def __init__(self):
            self.config=types.SimpleNamespace(num_hidden_layers=35,num_kv_shared_layers=20,enable_moe_block=False,
              hidden_size=1536,layer_types=['full_attention' if i%5==4 else 'sliding_attention' for i in range(35)],
              use_cache=False,return_dict=True,is_causal=True)
            self.layers=[Layer(i) for i in range(35)];self._unsloth_gemma4_decoder_layers=self.layers
            self.hidden_size_per_layer_input=0;self.unique_layer_types=set(self.config.layer_types)
            self.gradient_checkpointing=True;self.training=True
            self.rotary_emb=lambda h,pos,kind:(np.zeros((1,h.shape[1],4)),np.ones((1,h.shape[1],4)))
            self.norm=lambda h:h
    model=Model();environment={'UNSLOTH_RETURN_HIDDEN_STATES':'1','UNSLOTH_RETURN_LOGITS':'0'}
    loss_source=(B/'unsloth103-trainer-resume-source-v1/UnslothGRPOTrainer.py').read_bytes().decode()
    loss_code=binder.nested(compile(loss_source,'<actual full generated GRPO>','exec',dont_inherit=True),('grpo_accumulated_loss',))
    loss_callable=types.FunctionType(loss_code,{'__builtins__':vars(builtins)})
    def witness():
        return {'root':model.forward,'instance_slot':vars(model).get('forward'),'class_forward':Model.forward,
          'functions':(safe,merged,captured,core),'attach_carrier':False,
          'checkpoints':tuple((l,l._gradient_checkpointing_func) for l in model.layers),
          'safety_globals':{k:v for k,v in safety_globals.items() if k.startswith('_gemma4_') or k=='_arm_carrier_outstanding_marker'},
          'consumer':{'route':'ordinary_text_grpo_accumulated_loss','source_sha':proto.GRPO_SHA,
            'observed_hidden_width':1536,'environment':environment,'lm_callable':lambda **kw:None,
            'loss_callable':loss_callable,'loss_source':loss_source}}
    S=9;Q=4;h=np.arange(S*3,dtype=np.float64).reshape(1,S,3);pos=np.arange(S)[None,:]
    mask=np.tril(np.ones((1,1,S,S),bool));masks={'full_attention':mask,'sliding_attention':mask}
    kwargs=dict(inputs_embeds=h,attention_mask=masks,position_ids=pos,use_cache=False)
    original=model.forward(**kwargs);native_events=list(layer_events);layer_events.clear()
    w=witness();prepared=binder.prepare_binding(model,w,sources,proto)
    checks.append('actual_full_module_core_and_three_wrapper_code_signatures')
    for original_f,cloned,(_,_,call_cell) in zip(w['functions'],prepared['clones'],binder.PATHS):
        if call_cell is not None:
            assert original_f.__globals__ is cloned.__globals__ and original_f.__code__ is cloned.__code__
            for name,oldcell,newcell in zip(original_f.__code__.co_freevars,original_f.__closure__,cloned.__closure__):
                if name!=call_cell:assert oldcell is newcell
        assert original_f.__defaults__ is cloned.__defaults__
    checks.append('same_wrapper_code_globals_unrelated_closure_cells_attach_carrier')
    assert binder.bind_private_tail(model,None,sources,proto)['status']=='HELD_DEFAULT_OFF'
    binding=binder.bind_private_tail(model,w,sources,proto,enabled=True)
    ordinary=model.forward(**kwargs)
    assert np.array_equal(ordinary.last_hidden_state,original.last_hidden_state)
    assert [e[:2] for e in layer_events]==[e[:2] for e in native_events];layer_events.clear()
    checks.append('ordinary_dispatch_delegates_original_bound_callable')
    contract={'schema':1,'consumer':'ordinary_text_grpo_accumulated_loss','returned_rows':Q,'full_rows':S,'return_hidden_states':True}
    before_checkpoint=model.layers[0]._gradient_checkpointing_func
    selected=model.forward(**kwargs,**{proto.PRIVATE_KEY:contract})
    assert np.array_equal(selected.last_hidden_state,original.last_hidden_state[:,-Q:])
    assert [e[1] for e in layer_events]==[S]*15+[Q]*20
    assert np.array_equal(layer_events[15][2],pos[:,-Q:])
    assert len({e[3] for e in layer_events})==1 and force_events==[]
    assert model.layers[0]._gradient_checkpointing_func is not before_checkpoint
    assert model.layers[0]._gradient_checkpointing_func.func is before_checkpoint.func
    assert model.layers[0]._gradient_checkpointing_func.keywords['use_reentrant'] is False
    checks.append('selected_private_chain_prefix_full_tail_suffix_native_checkpoint_refresh')
    for change in ('core','root','class','attach','checkpoint','environment','consumer','source'):
        bad=witness();bad_sources=dict(sources)
        if change=='core':bad['functions']=(safe,merged,captured,lambda *a:None)
        if change=='root':bad['root']=types.MethodType(lambda *a:None,model)
        if change=='class':bad['class_forward']=lambda *a:None
        if change=='attach':bad['attach_carrier']=True
        if change=='checkpoint':bad['checkpoints']=tuple((l,base) for l in model.layers)
        if change=='environment':bad['consumer']=dict(bad['consumer'],environment={})
        if change=='consumer':bad['consumer']=dict(bad['consumer'],route='packed')
        if change=='source':bad_sources['model']+='\n'
        # Restore current owned instance slot witness; outer dispatcher is not a supported new binding root.
        binding['restore']();bad['root']=witness()['root'] if change!='root' else bad['root']
        bad['instance_slot']=None
        try:binder.prepare_binding(model,bad,bad_sources,proto)
        except (AssertionError,KeyError,AttributeError):pass
        else:raise AssertionError(('negative not rejected',change))
        checks.append('reject_'+change)
    final=binder.bind_private_tail(model,witness(),sources,proto,enabled=True)
    for extra in ({'past_key_values':object()},{'shared_kv_states':{}},{'labels':object()}):
        try:model.forward(**kwargs,**{proto.PRIVATE_KEY:contract},**extra)
        except AssertionError:pass
        else:raise AssertionError('unsupported selected inputs accepted')
    checks.append('reject_past_external_KV_labels_without_ordinary_changes')
    error=RuntimeError('native decoder error');native_error[0]=error
    try:model.forward(**kwargs,**{proto.PRIVATE_KEY:contract})
    except RuntimeError as exc:assert exc is error
    else:raise AssertionError('native error swallowed')
    assert collector.get(None) is None
    native_error[0]=None;checks.append('native_exception_identity_and_capture_finally_preserved')
    final['restore']();final['restore']()
    assert 'forward' not in vars(model) and Model.forward is safe and model.forward.__func__ is safe
    assert collector.get(None) is None
    checks.append('instance_restoration_idempotent_original_class_functions_collector_untouched')
    return {'status':'PASS_CPU_SOURCE_AND_MOCK_ONLY','passed':True,'checks':checks,
      'candidate_sha256':hashlib.sha256((H/'baseline32k-E2B-selective-tail-binding-candidate-v1.py').read_bytes()).hexdigest(),
      'sources':{k:{'path':str(paths[k]),'sha256':hashlib.sha256(v.encode()).hexdigest()} for k,v in sources.items()},
      'wall_s':time.monotonic()-start,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'qualification':{'source_code_closure_binding':True,'CPU_mock_wrapper_lifecycle':True,
        'actual_runtime_pointer_chain':False,'model_numerical':False,'producer_VJP_recompute':False,'quality':False,'MFU':False},
      'checkpoint_note':'Exact entry pointers verified; native original safety force re-creates partials. Base/args/keyword object identities retained after selected calls. No pristine checkpoint function changed by binder.',
      'consumer_note':'CPU consumer witnesses are mocks; root must supply real ordinary scoring callable and hidden-width/environment evidence before runtime binding.'}

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1500*1024**2,1500*1024**2))
    result=run();OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':result['passed'],'checks':len(result['checks']),'wall_s':result['wall_s']}))
