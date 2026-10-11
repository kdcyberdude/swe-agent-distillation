"""Native Gemma4 KV integer descriptors only; no framework/model weights."""
import ast
import collections
import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace as NS

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
CONFIG=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'
PINS={str(CONFIG):'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2',
    str(V/'v1/kv_cache_interface.py'):'1cf202f1a44d5bc5c3832b70b41507687ecceea3784e67a4f003bc0210d6eecb',
    str(V/'v1/core/kv_cache_utils.py'):'2666c9f113584e52e7521058efd2c0d9598544559dc942d3a3da87001a3fedf2',
    str(V/'transformers_utils/configs/gemma4.py'):'d14e49e06b86e854817951cd91b70ac2153ca4bd72381b154dcca1ba8d6ff9d6'}
POOL=4831838208

def require(ok,message):
    if not ok:raise ValueError(message)

def source(path):
    require(path.resolve()==path and 0<path.stat().st_size<=2**21,'Canonical single2MiB source/config')
    raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==PINS[str(path)],'Exact source/config pin');return raw

def definitions(path,names,namespace):
    tree=ast.parse(source(path));chosen=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    require({n.name for n in chosen}==set(names),'Exact native definition names')
    pre=ast.parse('from __future__ import annotations').body
    exec(compile(ast.fix_missing_locations(ast.Module(body=pre+chosen,type_ignores=[])),str(path)+':integer_descriptors','exec'),namespace)

def native():
    name='_grpo31_native_KV_integer_descriptors_v1';require(name not in sys.modules,'Fresh descriptor namespace')
    module=ModuleType(name);sys.modules[name]=module;n=vars(module)
    n.update(dataclass=dataclasses.dataclass,fields=dataclasses.fields,replace=dataclasses.replace,copy=copy,Counter=collections.Counter,
        defaultdict=collections.defaultdict,math=math,cast=lambda cls,value:value,cdiv=lambda x,y:(x+y-1)//y,
        KVQuantMode=NS(NONE=0),KVCacheGroupRole=NS(DEFAULT=0),get_dtype_size=lambda dtype:2 if dtype=='bfloat16' else (_ for _ in ()).throw(ValueError('Only actual BF16 KV')),
        logger=NS(info=lambda *a,**k:None,warning=lambda *a,**k:None))
    for cls in ('MambaSpec','MLAAttentionSpec','CircularBufferSpec','HiSparseHotSpec'):n[cls]=type(cls,(),{})
    definitions(V/'v1/kv_cache_interface.py',('KVCacheSpec','AttentionSpec','FullAttentionSpec','SlidingWindowSpec','UniformTypeKVCacheSpecs','KVCacheGroupSpec'),n)
    n['KVCacheSpecRegistry']=NS(get_uniform_type_base_spec=lambda spec:n['FullAttentionSpec'] if isinstance(spec,n['FullAttentionSpec']) else n['SlidingWindowSpec'])
    n['_glm5_next_tensor_layout']=lambda groups:None
    n['_is_deepseek_v4_eagle']=lambda config:False
    def no_draft(config,*a,**k):require(config.speculative_config is None,'No draft/speculation in original actor')
    n['_annotate_eagle_groups']=no_draft;n['_warn_if_unannotated_eagle_mamba']=no_draft
    definitions(V/'v1/core/kv_cache_utils.py',('create_kv_cache_group_specs','unify_kv_cache_spec_page_size',
        '_get_kv_cache_groups_uniform_page_size','_approximate_gcd','_get_packed_kv_cache_groups','_get_per_layer_spec',
        '_get_kv_cache_bytes_per_block','_pool_bytes_per_block','_max_memory_usage_bytes_from_groups'),n)
    layer=dict(copy=copy.copy);definitions(V/'transformers_utils/configs/gemma4.py',('gemma4_layer_config',),layer)
    n['gemma4_layer_config']=layer['gemma4_layer_config']
    return module

def calculate(context=32768,in_flight=1024):
    require(type(context)is int and 0<context<=32768 and type(in_flight)is int and in_flight>0,'Original context/in-flight bounds')
    module=native();n=vars(module)
    try:
        config=json.loads(source(CONFIG))['text_config'];require(config['num_kv_shared_layers']==0 and config['dtype']=='bfloat16','Actual zero shared layers/BF16 config')
        text=NS(**config);specs={};layers=[]
        for index,kind in enumerate(config['layer_types']):
            row=n['gemma4_layer_config'](text,index);cls=n['FullAttentionSpec'] if kind=='full_attention' else n['SlidingWindowSpec']
            kwargs=dict(block_size=16,num_kv_heads=row.num_key_value_heads,head_size=row.head_dim,dtype='bfloat16')
            if kind=='sliding_attention':kwargs['sliding_window']=config['sliding_window']
            spec=cls(**kwargs);name='model.layers.%d.self_attn.attn'%index;specs[name]=spec
            layers.append(dict(layer=index,kind=kind,KV_heads=row.num_key_value_heads,K_head_dim=row.head_dim,V_head_dim=row.head_dim,
                block_tokens=16,unpadded_page_bytes=spec.page_size_bytes,shared_target=None))
        cfg=NS(model_config=NS(max_model_len=context,hf_config=NS(model_type='gemma4')),
            max_in_flight_tokens=in_flight,parallel_config=NS(decode_context_parallel_size=1),speculative_config=None,
            attention_config=NS(hisparse_config=None),cache_config=NS(get_resolved_kv_cache_layout=lambda:NS(is_block_outermost=True)))
        paths={}
        for layout in ('uniform_page','block_outermost_packed'):
            groups=n['_get_kv_cache_groups_uniform_page_size'](n['unify_kv_cache_spec_page_size'](specs)) if layout=='uniform_page' else n['_get_packed_kv_cache_groups'](cfg,specs)
            per_request=n['_max_memory_usage_bytes_from_groups'](cfg,groups);pool_block=n['_pool_bytes_per_block'](groups)
            path=dict(group_count=len(groups),pool_block_bytes=pool_block,available_pool_blocks=POOL//pool_block,
                per_request_bound_bytes=per_request,per_request_pool_blocks=per_request//pool_block,
                groups=[dict(layers=g.layer_names,layer_count=len(g.layer_names),block_tokens=g.kv_cache_spec.block_size,
                    physical_page_bytes=g.kv_cache_spec.page_size_bytes,
                    request_blocks=(g.kv_cache_spec.max_memory_usage_pages(cfg) if isinstance(g.kv_cache_spec,n['UniformTypeKVCacheSpecs']) else g.kv_cache_spec.max_memory_usage_bytes(cfg)//g.kv_cache_spec.page_size_bytes)) for g in groups],
                occupancy={str(count):dict(required_bytes=count*per_request,headroom_bytes=POOL-count*per_request,
                    bounded_requests_fit=count*(per_request//pool_block)<=POOL//pool_block) for count in (1,2,6)})
            paths[layout]=path
        full_only=sum(((context+15)//16)*spec.page_size_bytes for spec in specs.values() if isinstance(spec,n['FullAttentionSpec']))
        return dict(schema='grpo31_native_KV_source_descriptor_bound_v1',context=context,in_flight_tokens=in_flight,
            native_KV_pool_bytes=POOL,shared_layer_count=0,physical_KV_layer_count=60,layers=layers,source_layout_cases=paths,
            full_attention_only_lower_bound_per_request_bytes=full_only,
            simultaneous_full_context_occupancy_guaranteed=False,actual_resolved_layout=None,actual_allocated_groups=None,
            actual_free_pages=None,actual_model_graph_workspace_headroom=None,actual_fit_qualified=False)
    finally:sys.modules.pop(module.__name__,None)

if __name__=='__main__':print('DEFAULT_OFF_NATIVE_KV_SOURCE_DESCRIPTORS_ONLY')
