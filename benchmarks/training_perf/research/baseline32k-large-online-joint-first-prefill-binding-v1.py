"""Default-off owned online-D512/native-streamed-D256 noGrad first-prefill diagnostic."""
import hashlib
import importlib.util
import json
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path('/env/venv/lib/python3.12/site-packages')
STREAM_SHA = '6c3a49540cd6faba90ad0bf61a9c885f17d91a1520591506984142807ee33ba4'
D512_SHA = 'b2d7f5068e101f1c3e134c23d2d012c8790cd0cfc0c43f3651a03a87ab90b58d'
ONLINE_SHA = '0f23d90ec4bafa6000de1fd72172b09b50e05bbf6e2e3a430628e996777d917e'
REFERENCE_SHA = 'db9b10914caa91fdf29aaa913145b666597e33adba8d28a6a2bd811c54cde707'
SOURCE_SHA = {
    'unsloth_zoo/temporary_patches/gemma4_banded_attention.py': '43666b3dfdab4f0c12b0c2ac2054c3f61cc39f89112f363635eace4941c30beb',
    'unsloth_zoo/temporary_patches/gemma4_flash_sliding.py': '6307bc8772dc02dad97402a5d7d5248c503222794d8ecc712d307db0485d1b13',
    'transformers/generation/utils.py': 'a3082935eb4f2bf0737b6c7bb1f54acd2f6274db77da08450cad0bb172191408',
    'transformers/models/gemma4/modeling_gemma4.py': '64ecac478c7d11b9a6993ea194bdf98ce867d0e6d361295d976140e0ded53933',
}


class PrefillComplete(BaseException):
    """Private diagnostic frontier; never a completed generation or learner."""


def pinned_module(mount, host_name, digest):
    path = Path(mount)
    if not path.exists():
        path = HERE / host_name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path)
    spec = importlib.util.spec_from_file_location('_joint_prefill_'+path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def geometry(value):
    if value is None:
        return None
    return dict(shape=list(value.shape), stride=list(value.stride()),
                dtype=str(value.dtype), device=str(value.device))


def code_signature(code):
    return (code.co_code,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,
            code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount,code.co_flags,
            tuple(code_signature(x) if isinstance(x,types.CodeType) else x for x in code.co_consts))


def native_code_gate(function, relative, name):
    """Compare actual function code with compile-only original FULL source context."""
    raw=(SITE/relative).read_bytes();assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA[relative]
    module=compile(raw,str(SITE/relative),'exec',dont_inherit=True)
    def find(code):
        found=[]
        for child in code.co_consts:
            if isinstance(child,types.CodeType):
                if child.co_name==name:found.append(child)
                found.extend(find(child))
        return found
    originals=find(module);assert len(originals)==1
    assert code_signature(function.__code__)==code_signature(originals[0]), 'Unknown actual native function: '+name


def bind_prefill(owner, native_prefill, torch, result):
    """Delegate the original whole-model _prefill, then stop before any sampling."""
    assert '_prefill' not in vars(owner), 'Unknown instance prefill override'
    original = owner._prefill
    assert original.__func__ is native_prefill and original.__self__ is owner
    state = result['joint_first_prefill']

    def stopped(self, input_ids, generation_config, model_kwargs, *args, **kwargs):
        assert self is owner and state['entered_calls'] == 0
        assert isinstance(input_ids, torch.Tensor) and tuple(input_ids.shape) == (2, 31488)
        assert generation_config.prefill_chunk_size is None
        assert generation_config.max_new_tokens == 1024 and model_kwargs.get('use_cache') is True
        assert not torch.is_grad_enabled(), 'Allocation-only native inference frontier'
        state.update(entered_calls=1, input_ids=geometry(input_ids), max_new_tokens=1024,
                     combined_cap=32512, prefill_chunk_size=None,
                     cache_type=type(model_kwargs.get('past_key_values')).__name__,
                     cache_occupied_extent=None, cache_capacity_extent=None)
        output = original(input_ids, generation_config, model_kwargs, *args, **kwargs)
        # The unchanged GenerationMixin._prefill returned the entire native
        # model call, including all decoder layers and its original LM head.
        state.update(native_entire_model_prefill_returned=True,
                     output_class=type(output).__name__, logits=geometry(output.logits))
        assert state['local_returned_calls'] == 50 and state['global_returned_calls'] == 10
        assert state['local_errors'] == 0 and state['global_errors'] == 0
        state['explicit_stop_issued'] = True
        raise PrefillComplete('Entire native B2/S31488 model prefill returned; stop before sampling')

    private = types.MethodType(stopped, owner)
    owner._prefill = private

    def restore():
        assert owner._prefill is private
        del owner._prefill
        assert owner._prefill.__func__ is native_prefill
        state['prefill_method_restored'] = True
    return restore


def operation_basis_gate(path):
    basis=json.loads(path.read_text())
    assert basis['schema']=='baseline32k_online_joint_first_prefill_basis_v1'
    assert basis['root_authorized_prefill_screen'] is True and basis['owned_operation_cleanup_verified'] is True
    assert basis['primitive_source_sha256']==ONLINE_SHA and basis['reference_source_sha256']==REFERENCE_SHA
    assert basis['binding_source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    references=basis['closed_long_operations'];assert len(references)==2
    assert {tuple(x['SM']) for x in references}=={(12,0),(8,9)}
    for item in references:
        raw=Path(item['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['sha256']
        evidence=json.loads(raw)
        assert evidence['closed'] is True and evidence['passed'] is True and 'error' not in evidence
        assert evidence['source_sha256']==item['worker_sha256'] and evidence['candidate_source_sha256']==ONLINE_SHA
        assert evidence['SM']==item['SM'] and evidence['shape']==[2,32,31488,512]
        assert evidence['oracle_sanity']['passed'] and evidence['full_output_finite'] and evidence['full_LSE_finite']
        errors=evidence['selected_errors']
        assert errors['finite'] and errors['relative_L2']<=.01 and errors['normalized_quantiles'][-1]<=.25
        assert evidence['selected_LSE_maximum_error']<=.005 and evidence['maximum_Torch_allocated_bytes']<=10*2**30
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        qualified_SM=[x['SM'] for x in references],scope='Closed synthetic-shape forward evidence only; actual model/BW/quality remain unqualified')


def install(torch, model, result):
    result['online_operation_basis']=operation_basis_gate(Path('/input/online-D512-basis.json'))
    reference_module=pinned_module('/input/online_joint_selected_reference.py', 'baseline32k-large-online-joint-first-prefill-selected-reference-v1.py', REFERENCE_SHA)
    verify_selected=reference_module.verify_selected
    for relative, digest in SOURCE_SHA.items():
        assert hashlib.sha256((SITE/relative).read_bytes()).hexdigest() == digest, relative
    from transformers.generation.utils import GenerationMixin
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration, Gemma4TextAttention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from unsloth_zoo.temporary_patches import gemma4_banded_attention as banded
    from unsloth_zoo.temporary_patches import gemma4_flash_sliding as flash

    native_code_gate(GenerationMixin._prefill,'transformers/generation/utils.py','_prefill')
    native_code_gate(flash._sdpa_maybe_flash_sliding,'unsloth_zoo/temporary_patches/gemma4_flash_sliding.py','_sdpa_maybe_flash_sliding')
    native_code_gate(banded._mask_is_plain_band,'unsloth_zoo/temporary_patches/gemma4_banded_attention.py','_mask_is_plain_band')
    native_code_gate(banded._banded_sdpa_core,'unsloth_zoo/temporary_patches/gemma4_banded_attention.py','_banded_sdpa_core')

    stream = pinned_module('/input/streamed-D256-v1.py', 'baseline32k-large-banded-prefill-candidate-v1.py', STREAM_SHA)
    global_binding = pinned_module('/input/owned-D512-binding-v1.py', 'baseline32k-large-D512-prealigned-bias-integration-v1.py', D512_SHA)
    owned_globals = global_binding.capture_owned_modules(model, Gemma4TextAttention)
    locals_ = [m for _, m in model.named_modules() if type(m) is Gemma4TextAttention and m.is_sliding is True]
    assert len(locals_) == 50 and {m.layer_idx for m in locals_} == set(range(60))-set(global_binding.LAYER_IDS)
    assert all(m.head_dim == 256 and m.num_key_value_groups == 2 and m.scaling == 1.0 and m.sliding_window == 1024 for m in locals_)
    owners = [m for _, m in model.named_modules() if type(m) is Gemma4ForConditionalGeneration]
    assert len(owners) == 1
    assert flash._sdpa_maybe_flash_sliding.__globals__ is vars(flash)
    assert flash._banded_sdpa_core is banded._banded_sdpa_core
    assert flash._mask_is_plain_band is banded._mask_is_plain_band
    assert flash._HAS_FA2 is False and flash._enabled() is True, 'Retain the original banded route, never force a backend'
    candidate = stream.create_candidate(torch)
    state = dict(entered_calls=0, native_entire_model_prefill_returned=False,
                 explicit_stop_issued=False, local_entered_calls=0, local_returned_calls=0,
                 global_entered_calls=0, global_returned_calls=0, local_errors=0, global_errors=0,
                 local_last=None, global_rows=[], verified_global_device_indices=[], prefill_method_restored=False,
                 attention_bindings_restored=False,
                 scope='Joint allocation-only prefill; unchanged native full-mask verdict. No generation, reward, learner, Adam, timing, MFU or quality qualification.')
    result['joint_first_prefill'] = state
    original_core = flash._banded_sdpa_core

    def local_core(query, key, value, w, scaling, dropout, groups):
        state['local_entered_calls'] += 1
        assert state['local_entered_calls'] <= 50
        state['local_last'] = dict(query=geometry(query), key=geometry(key), value=geometry(value),
                                  window=w, scale=scaling, dropout=dropout, GQA=groups,
                                  native_full_plain_band_gate='Preserved original caller predicate before this core')
        try:
            output = candidate(query, key, value, w, scaling, dropout, groups)
        except BaseException:
            state['local_errors'] += 1
            raise
        state['local_returned_calls'] += 1
        return output

    import triton
    online_module = pinned_module('/input/online-D512-v2.py', 'baseline32k-D512-online-GQA-prefill-candidate-v2.py', ONLINE_SHA)
    online = online_module.create_candidate(torch,triton)
    verified_devices=set()
    prior_router = ALL_ATTENTION_FUNCTIONS['sdpa']
    global_ids = frozenset(id(m) for m in owned_globals)

    def counted(module, query, key, value, attention_mask, *args, **kwargs):
        selected = id(module) in global_ids
        if selected:
            state['global_entered_calls'] += 1
            assert state['global_entered_calls'] <= 10
            state['global_rows'].append(dict(layer=module.layer_idx, query=geometry(query),
                key=geometry(key), value=geometry(value), original_mask=geometry(attention_mask),
                scale=kwargs.get('scaling'), dropout=kwargs.get('dropout'), is_causal=kwargs.get('is_causal')))
        try:
            if selected:
                assert state['entered_calls']==1 and not torch.is_grad_enabled()
                assert not args and kwargs.get('scaling')==1.0 and kwargs.get('dropout',0.0)==0.0
                assert isinstance(attention_mask,torch.Tensor) and attention_mask.dtype==torch.bool
                with torch.cuda.device(query.device):
                    output,LSE=online(query,key,value,attention_mask,scale=kwargs['scaling'])
                    state['global_rows'][-1]['online_resources']=online.last_resources
                    if query.device.index not in verified_devices:
                        verdict=verify_selected(torch,query,key,value,attention_mask,output,LSE)
                        state['global_rows'][-1]['actual_model_selected_reference']=verdict
                        assert verdict['passed'], 'Actual model selectedrow forward/LSE reference failed'
                        verified_devices.add(query.device.index)
                        state['verified_global_device_indices']=sorted(verified_devices)
                del LSE
                output=(output.transpose(1,2).contiguous(),None)
            else:
                output = prior_router(module, query, key, value, attention_mask, *args, **kwargs)
        except BaseException:
            if selected: state['global_errors'] += 1
            raise
        if selected: state['global_returned_calls'] += 1
        return output

    ALL_ATTENTION_FUNCTIONS['sdpa'] = counted
    flash._banded_sdpa_core = local_core
    try:
        restore_prefill = bind_prefill(owners[0], GenerationMixin._prefill, torch, result)
    except BaseException:
        flash._banded_sdpa_core = original_core
        ALL_ATTENTION_FUNCTIONS['sdpa'] = prior_router
        raise

    def restore():
        restore_prefill()
        assert flash._banded_sdpa_core is local_core and ALL_ATTENTION_FUNCTIONS['sdpa'] is counted
        flash._banded_sdpa_core = original_core
        ALL_ATTENTION_FUNCTIONS['sdpa'] = prior_router
        state['attention_bindings_restored'] = True
    return restore


if __name__ == '__main__':
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
