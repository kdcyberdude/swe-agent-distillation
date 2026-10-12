"""Default-off private large D512 prealigned-bias router; GPU numerical gate held."""
import hashlib
import importlib.util
import json
from pathlib import Path
import types

ROUTER=Path('/input/original-gemma512-router-v2.py')
PRIMITIVE=Path('/input/prealigned-bias-primitive-v1.py')
BASIS=Path('/input/prealigned-bias-router-basis.json')
ROUTER_SHA='893b192cba87ced9b9535ae234f07e8ed1b636469572edc4e86f171f5ecfa999'
PRIMITIVE_SHA='abce70a95ac5322d5382bc48d9df96d6c1ca7ad23578c8e0b2c2904a2e542a5c'
MAX_BIAS_BYTES=8*2**30
MAX_INDEX_ELEMENTS=2**31-256
RESERVE_BYTES=512*2**20


def prepare_router(text):
    assert hashlib.sha256(text.encode()).hexdigest()==ROUTER_SHA
    before='        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):\n'
    after="""        if attention_mask is not None and attention_mask.dtype == torch.bool and query.shape[1] == 32:
            attention_mask = _baseline_convert_bool_mask(attention_mask, query, key)
"""+before
    assert text.count(before)==1
    changed=text.replace(before,after,1)
    assert changed.replace(after,before,1)==text
    compile(changed,'<private prealigned router>','exec',dont_inherit=True)
    return changed


def prepare_primitive(text):
    assert hashlib.sha256(text.encode()).hexdigest()==PRIMITIVE_SHA
    before="assert count*2<=1024*2**20, 'Boundedoperation constructor<=1GiB; full31Kmodel integration held'"
    after="assert count*2<=8*2**30, 'Rootexplicit8GiB integration mask cap'"
    assert text.count(before)==1
    changed=text.replace(before,after,1);assert changed.replace(after,before,1)==text
    compile(changed,'<private8GiBconstructor>','exec',dont_inherit=True)
    return changed


def bound_layout(physical,padded,free_bytes,allocated_bytes,allocator_limit_bytes):
    count=physical[0]*physical[1]*physical[2]*padded;size=count*2
    assert size<=MAX_BIAS_BYTES, 'Explicit8GiB mask backing cap'
    # Originalprimitive computesprogramid*256 inint32 before i64; do not silently
    # widenits already-reviewed kernel. Required3.814GiBcase fits this bound.
    assert count<=MAX_INDEX_ELEMENTS, 'Held original int32 launch-index range'
    assert free_bytes>=size+RESERVE_BYTES, 'Insufficient actualfreeGPU memory+512MiB reserve'
    assert allocated_bytes+size<=allocator_limit_bytes, 'Root per-device allocated-memory guard'
    return count,size


def load_private(path,digest,name):
    text=path.read_text();assert hashlib.sha256(text.encode()).hexdigest()==digest
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,text


def clone_function(module,text,name,extra):
    compiled=compile(text,'<private router integration>','exec',dont_inherit=True)
    code=next(x for x in compiled.co_consts if isinstance(x,types.CodeType) and x.co_name==name)
    old=getattr(module,name);assert code.co_freevars==old.__code__.co_freevars==()
    globals_copy=dict(old.__globals__);globals_copy.update(extra)
    return types.FunctionType(code,globals_copy,old.__name__,old.__defaults__,old.__closure__)


def validate_basis(basis):
    assert basis['schema']=='baseline32k_prealigned_bias_router_basis_v1'
    assert basis['root_authorized_prefill_screen'] is True
    assert basis['primitive_source_sha256']==PRIMITIVE_SHA and basis['router_source_sha256']==ROUTER_SHA
    assert basis['integration_max_bias_bytes']==MAX_BIAS_BYTES
    assert set(basis['numerically_qualified_SM'])=={'12.0','8.9'}
    assert basis['passed_closed_primitive_operations'] is True and basis['owned_operation_cleanup_verified'] is True
    assert basis['primitive_reference_evidence'] and basis['per_device_Torch_allocated_limit_bytes']
    return basis


def install_gemma512_router(torch,result):
    basis=validate_basis(json.loads(BASIS.read_text()))
    earned_SM=set()
    for item in basis['primitive_reference_evidence']:
        raw=Path(item['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==item['sha256']
        evidence=json.loads(raw)
        assert evidence['closed'] and evidence['passed'] and evidence['source_sha256']==PRIMITIVE_SHA
        assert {x['name'] for x in evidence['cases']}=={'aligned_K96','unaligned_K97'}
        assert all(x['passed'] and x['constructor_exact_values'] for x in evidence['cases'])
        earned_SM.add('.'.join(str(x) for x in evidence['actual_SM']))
    assert earned_SM=={'12.0','8.9'}, 'Missing actualarchitecture-specific primitive qualification'
    primitive,text=load_private(PRIMITIVE,PRIMITIVE_SHA,'_private_original_bias_primitive')
    maker=clone_function(primitive,prepare_primitive(text),'create_bias',{})
    import triton
    convert=maker(torch,triton)
    state=dict(calls=0,last=None,restored=False,cap_bytes=MAX_BIAS_BYTES,
        numerical_basis=basis['primitive_reference_evidence'],scope='Eagernativeboolrepresentation only; noquality/MFU/memorypeak promotion.')
    result['prealigned_bool_bias']=state
    def guarded(mask,query,key):
        assert not torch.compiler.is_compiling(), 'HOLD compiled/SymInt nativebias prealignment'
        assert all(type(x) is int for x in tuple(mask.shape)+tuple(mask.stride()))
        assert query.dtype==torch.bfloat16 and mask.dtype==torch.bool and not mask.requires_grad
        assert mask.device==query.device==key.device
        assert mask.shape[0] in (1,query.shape[0]) and mask.shape[1] in (1,query.shape[1])
        assert mask.shape[2] in (1,query.shape[2]) and mask.shape[3]==key.shape[2]
        physical,padded,_=primitive.layout(tuple(mask.shape),tuple(mask.stride()))
        free,total=torch.cuda.mem_get_info(query.device);allocated=torch.cuda.memory_allocated(query.device)
        limit=basis['per_device_Torch_allocated_limit_bytes'][str(query.device.index)]
        count,size=bound_layout(physical,padded,free,allocated,limit)
        bias=convert(mask)
        assert tuple(bias.shape)==tuple(mask.shape) and bias.dtype==torch.bfloat16
        assert bias.stride(-1)==1 and all(x%8==0 for x in bias.stride()[:-1])
        state['calls']+=1;state['last']=dict(original_bool_shape=list(mask.shape),original_bool_stride=list(mask.stride()),
            prealigned_bias_stride=list(bias.stride()),backing_bytes=size,device=str(query.device),
            before_free_bytes=free,before_allocated_bytes=allocated,
            after_allocated_bytes=torch.cuda.memory_allocated(query.device),preprocess_reallocation_proved=False)
        return bias
    router,text=load_private(ROUTER,ROUTER_SHA,'_private_original_router_v2')
    install=clone_function(router,prepare_router(text),'install_gemma512_router',{'_baseline_convert_bool_mask':guarded})
    prior_restore=install(torch,result)
    def restore():
        prior_restore();state['restored']=True
    return restore

if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_Docker_calls":0,"integration_installed":false}')
