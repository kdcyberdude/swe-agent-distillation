"""Default-off, witness-gated instance binding; no framework imports or global patches."""
import functools, hashlib, types

PROTOTYPE_SHA='625aeab8ccf5a9f6e146154604a163daea0e3310ead497cfa9df3c8581c9dd96'
SOURCE_PINS={
 'model':'64ecac478c7d11b9a6993ea194bdf98ce867d0e6d361295d976140e0ded53933',
 'safety':'dfd91e12f440b58c14c83969683f87787f0cdc5dee38e7c2266476073017034d',
 'merge':'9804a89f4a3d4315b69405fd58b645b16f7400016da00350c1f89f081b77748d',
 'capture':'b0d122c82272dabbe6bb090925a6f727dce008a24be9dcb7e829735dce2587e2',
 'doc':'d7f21a97e0002b9a0f432eaa89be38d9a68ee663bd41cb7b416731c4f6257bf8'}
PATHS=(('safety',('_make_kv_shared_use_cache_false_safe_forward','forward'),'_orig_forward'),
 ('merge',('merge_with_config_defaults','wrapper'),'func'),
 ('capture',('capture_outputs','wrapped_fn','wrapper'),'func'),
 ('model',('Gemma4TextModel','forward'),None))

def nested(code,path):
    for name in path:
        found=[c for c in code.co_consts if isinstance(c,types.CodeType) and c.co_name==name]
        assert len(found)==1, ('ambiguous code',path,name)
        code=found[0]
    return code

def signature(code):
    """Whole compiler-context identity, excluding filenames/line locations only."""
    constants=tuple(signature(x) if isinstance(x,types.CodeType) else x for x in code.co_consts)
    return (code.co_code,constants,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,
            code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount,code.co_flags,
            code.co_stacksize,code.co_exceptiontable)

def make_cell(value):
    return (lambda:value).__closure__[0]

def copy_function(original,code,globals_,closure):
    result=types.FunctionType(code,globals_,original.__name__,original.__defaults__,closure)
    result.__kwdefaults__=original.__kwdefaults__
    result.__annotations__=original.__annotations__.copy()
    result.__dict__.update(original.__dict__)
    result.__doc__=original.__doc__;result.__qualname__=original.__qualname__
    result.__module__=original.__module__
    return result

def prepare_binding(model,witness,sources,prototype):
    """Verify actual pointers before creating clones. Never mutates model or originals."""
    assert set(sources)==set(SOURCE_PINS)
    for name,text in sources.items():
        assert hashlib.sha256(text.encode()).hexdigest()==SOURCE_PINS[name], ('source',name)
    assert hashlib.sha256(prototype.__file_bytes__).hexdigest()==PROTOTYPE_SHA
    cfg=model.config
    assert cfg.num_hidden_layers==35 and cfg.num_kv_shared_layers==20 and not cfg.enable_moe_block
    original=model.forward
    assert isinstance(original,types.MethodType) and original.__self__ is model
    assert witness['root'].__self__ is model and witness['root'].__func__ is original.__func__
    assert vars(model).get('forward') is witness['instance_slot']
    assert type(model).forward is witness['class_forward']
    functions=tuple(witness['functions'])
    assert len(functions)==4 and functions[0] is original.__func__
    expected={name:compile(text,'<pinned '+name+'>','exec',dont_inherit=True) for name,text in sources.items()}
    for i,(source,path,call_cell) in enumerate(PATHS):
        f=functions[i]
        assert type(f) is types.FunctionType and signature(f.__code__)==signature(nested(expected[source],path)), ('code',i)
        if call_cell is not None:
            cells=dict(zip(f.__code__.co_freevars,f.__closure__ or ()))
            assert cells[call_cell].cell_contents is functions[i+1], ('closure',i)
            if i>0:assert f.__wrapped__ is functions[i+1]
    safety_cells=dict(zip(functions[0].__code__.co_freevars,functions[0].__closure__))
    assert safety_cells['attach_carrier'].cell_contents is witness['attach_carrier']
    # Current TF5.8 native function-scoped KV only; old module carrier semantics held.
    assert witness['attach_carrier'] is False
    consumer=witness['consumer']
    assert consumer['route']=='ordinary_text_grpo_accumulated_loss'
    assert consumer['source_sha']==prototype.GRPO_SHA and consumer['observed_hidden_width']==1536==cfg.hidden_size
    assert consumer['environment'].get('UNSLOTH_RETURN_HIDDEN_STATES','0')=='1'
    assert consumer['environment'].get('UNSLOTH_RETURN_LOGITS','0')=='0'
    assert callable(consumer['lm_callable']) and callable(consumer['loss_callable'])
    assert hashlib.sha256(consumer['loss_source'].encode()).hexdigest()==prototype.GRPO_SHA
    assert type(consumer['loss_callable']) is types.FunctionType
    assert signature(consumer['loss_callable'].__code__)==signature(nested(
        compile(consumer['loss_source'],'<pinned full GRPO>','exec',dont_inherit=True),('grpo_accumulated_loss',)))
    checkpoints=tuple(witness['checkpoints'])
    assert len(checkpoints)==35 and len(model.layers)==35
    for i,(layer,pointer) in enumerate(checkpoints):
        assert layer is model.layers[i] and layer._gradient_checkpointing_func is pointer and callable(pointer)
        assert isinstance(pointer,functools.partial) and pointer.keywords.get('use_reentrant') is False
    for name,pointer in witness['safety_globals'].items():
        assert name in ('_gemma4_force_nonreentrant_checkpointing','_gemma4_attach_shared_kv_carrier',
                        '_gemma4_clear_shared_kv_carrier','_gemma4_carrier_overlap_unsafe','_arm_carrier_outstanding_marker')
        assert functions[0].__globals__[name] is pointer
    assert set(witness['safety_globals'])=={'_gemma4_force_nonreentrant_checkpointing','_gemma4_attach_shared_kv_carrier',
                                          '_gemma4_clear_shared_kv_carrier','_gemma4_carrier_overlap_unsafe','_arm_carrier_outstanding_marker'}
    assert signature(witness['safety_globals']['_gemma4_force_nonreentrant_checkpointing'].__code__)==signature(
        nested(expected['safety'],('_gemma4_force_nonreentrant_checkpointing',)))
    changed,_=prototype.prepare_private_textmodel_source(sources['model'])
    selected_code=nested(compile(changed,'<private full model>','exec',dont_inherit=True),('Gemma4TextModel','forward'))
    core=functions[-1]
    private_globals=core.__globals__.copy()
    assert not any(name in private_globals for name in ('_baseline_validate_selection','_baseline_selected_tail_transition'))
    private_globals.update(_baseline_validate_selection=prototype.validate_selection,
                           _baseline_selected_tail_transition=prototype.selected_tail_transition)
    child=copy_function(core,selected_code,private_globals,core.__closure__)
    clones=[child]
    for f,(_,_,call_cell) in reversed(tuple(zip(functions[:-1],PATHS[:-1]))):
        cells=list(f.__closure__);index=f.__code__.co_freevars.index(call_cell)
        old_child=cells[index].cell_contents;cells[index]=make_cell(child)
        cloned=copy_function(f,f.__code__,f.__globals__,tuple(cells))
        if cloned.__dict__.get('__wrapped__') is old_child:cloned.__wrapped__=child
        child=cloned;clones.append(child)
    def check_pointers():
        assert type(model).forward is witness['class_forward']
        # The ORIGINAL safety wrapper re-creates a partial each active forward.
        # Preserve base/kwargs semantics, not an invalid cross-call partial identity.
        for layer,pointer in checkpoints:
            now=layer._gradient_checkpointing_func
            assert isinstance(now,functools.partial) and now.func is pointer.func and now.args==pointer.args
            assert set(now.keywords)==set(pointer.keywords)
            assert all(now.keywords[k] is v for k,v in pointer.keywords.items())
        assert consumer['environment'].get('UNSLOTH_RETURN_HIDDEN_STATES','0')=='1'
        assert consumer['environment'].get('UNSLOTH_RETURN_LOGITS','0')=='0'
    def selected_dispatch(self,*args,**kwargs):
        assert self is model
        if kwargs.get(prototype.PRIVATE_KEY) is None:return original(*args,**kwargs)
        check_pointers()
        try:
            assert not args, 'selected handoff requires explicit named arguments'
            assert kwargs.get('past_key_values') is None
            assert 'shared_kv_states' not in kwargs, 'external borrowed KV is unsupported'
            prototype.validate_selection(kwargs[prototype.PRIVATE_KEY],cfg,kwargs.get('use_cache'),kwargs)
            return child(self,*args,**kwargs)
        finally:check_pointers()
    return dict(original=original,selected_function=child,dispatcher=selected_dispatch,
                clones=tuple(reversed(clones)),check_pointers=check_pointers,
                instance_slot=witness['instance_slot'],class_forward=witness['class_forward'])

def bind_private_tail(model,witness,sources,prototype,*,enabled=False):
    """Opt-in mutation of ONLY this instance.forward; explicit unknowns remain HELD."""
    if not enabled:return {'status':'HELD_DEFAULT_OFF','runtime_binding':False}
    assert witness is not None, 'actual callable/checkpoint witnesses required'
    prepared=prepare_binding(model,witness,sources,prototype)
    bound=types.MethodType(prepared['dispatcher'],model)
    model.forward=bound
    restored=False
    def restore():
        nonlocal restored
        if restored:return
        assert vars(model).get('forward') is bound, 'foreign instance forward mutation'
        prepared['check_pointers']()
        if prepared['instance_slot'] is None:delattr(model,'forward')
        else:model.forward=prepared['instance_slot']
        assert model.forward.__func__ is prepared['original'].__func__
        restored=True
    return {'status':'BOUND_INSTANCE_ONLY','restore':restore,'prepared':prepared,
            'ordinary_callable':prepared['original'],'runtime_numerical_qualified':False,
            'LM_hidden_return_wrapper_and_output_witness_qualification':'HELD'}

if __name__=='__main__':
    print('{"default_off":true,"runtime_bindings":0,"framework_imports":0}')
