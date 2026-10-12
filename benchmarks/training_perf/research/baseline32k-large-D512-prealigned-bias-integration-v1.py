"""Default-off owned-module D512 binding; reuse the frozen private cap-only router."""
import hashlib, importlib.util, pathlib, types
CORE=pathlib.Path('/input/original-large-prealigned-router-candidate-v1.py')
CORE_SHA='7e32310e4ee9b1f6a1a1b33fda37169f43439fea8302ae2e1bf599636320c829'
LAYER_IDS=(5,11,17,23,29,35,41,47,53,59)

def capture_owned_modules(model,expected_attention_class):
    """Capture actual modules AFTER PEFT wrapping; exact class and native 31B configuration."""
    assert expected_attention_class.__name__=='Gemma4TextAttention'
    modules=[]
    for _,module in model.named_modules():
        if type(module) is not expected_attention_class or getattr(module,'is_sliding',None) is not False:
            continue
        cfg=module.config
        assert (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.num_attention_heads,
            cfg.num_global_key_value_heads,cfg.global_head_dim,cfg.num_kv_shared_layers)==(5376,21504,60,32,4,512,0)
        assert cfg.attention_k_eq_v is True and cfg.attention_dropout==0.0
        assert module.head_dim==512 and module.num_key_value_groups==8 and module.scaling==1.0
        assert module.layer_type=='full_attention' and module.layer_idx in LAYER_IDS
        modules.append(module)
    assert len(modules)==10 and len({id(m) for m in modules})==10
    assert {m.layer_idx for m in modules}==set(LAYER_IDS)
    return tuple(modules)

def owned_router_source(core,text):
    changed=core.prepare_router(text)
    before='        if attention_mask is not None and attention_mask.dtype == torch.bool and query.shape[1] == 32:\n'
    after='        if attention_mask is not None and attention_mask.dtype == torch.bool and query.shape[1] == 32 and id(module) in _baseline_owned_module_ids:\n'
    assert changed.count(before)==1
    modified=changed.replace(before,after,1);assert modified.replace(after,before,1)==changed
    compile(modified,'<private owned D512 bias route>','exec',dont_inherit=True)
    return modified

def install_gemma512_router(torch,result,*,owned_modules):
    assert type(owned_modules) is tuple and len(owned_modules)==10 and len({id(m) for m in owned_modules})==10
    # Revalidate supplied pointers rather than accepting a guessed id list.
    expected=type(owned_modules[0])
    class OwnerView:
        def named_modules(self):return [(str(i),m) for i,m in enumerate(owned_modules)]
    assert capture_owned_modules(OwnerView(),expected)==owned_modules
    text=CORE.read_text();assert hashlib.sha256(text.encode()).hexdigest()==CORE_SHA
    spec=importlib.util.spec_from_file_location('_private_frozen_cap_only_bias_router',CORE)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    ids=frozenset(id(m) for m in owned_modules)
    def prepare(source):return owned_router_source(core,source)
    def clone(module,source,name,extra):
        return core.clone_function(module,source,name,{**extra,'_baseline_owned_module_ids':ids,
            '_baseline_owned_module_refs':owned_modules})
    globals_copy=dict(core.install_gemma512_router.__globals__)
    globals_copy.update(prepare_router=prepare,clone_function=clone)
    installer=types.FunctionType(core.install_gemma512_router.__code__,globals_copy,
        core.install_gemma512_router.__name__,core.install_gemma512_router.__defaults__,core.install_gemma512_router.__closure__)
    prior_restore=installer(torch,result)
    state=dict(module_ids=sorted(ids),layer_indices=sorted(m.layer_idx for m in owned_modules),
        restored=False,core_source_sha256=CORE_SHA,
        scope='Bias rewrite ONLY on these actual large D512 modules; all other original router paths retain their exact mask. No persistent torch operator override or mask cache.')
    result['owned_D512_prealigned_bias_binding']=state
    def restore():
        prior_restore();state['restored']=True
    return restore

if __name__=='__main__':
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0,"integration_installed":false}')
