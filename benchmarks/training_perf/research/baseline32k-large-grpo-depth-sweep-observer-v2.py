"""Original passive observers with actual hybrid local16/global32 cache pages."""
import ast
from pathlib import Path
prior=__import__('baseline32k-large-grpo-depth-sweep-observer-v1')
changes=[
    ("return dict(D=512,KV=4,window=None) if index%6==5 else dict(D=256,KV=16,window=1024)",
     "return dict(D=512,KV=4,window=None,block_tokens=32) if index%6==5 else dict(D=256,KV=16,window=1024,block_tokens=16)"),
    ("tuple(cache.shape[1:])==(4,16,1024)","tuple(cache.shape[1:])==(4,32,1024)"),
    ("positions//16","positions//32"),("positions%16","positions%32"),
    ("logical_pages=list(range(101))","logical_pages=list(range(51))"),
    ("metadata.block_table[0,:101]","metadata.block_table[0,:51]"),
    ("            if target:\n                try:","            if target:\n                observed_contract=None\n                try:"),
    ("                    require(attention.kv_sharing_target_layer_name is None",
     "                    observed_contract=dict(kv_sharing_target_layer_name=attention.kv_sharing_target_layer_name,\n"
     "                        kv_cache_dtype=attention.kv_cache_dtype,cache_dtype=str(kv_cache.dtype),\n"
     "                        cache_shape=list(kv_cache.shape),cache_stride=list(kv_cache.stride()),\n"
     "                        K_scale=float(attention._k_scale.item()),V_scale=float(attention._v_scale.item()),\n"
     "                        scale=self.scale,logits_soft_cap=self.logits_soft_cap)\n"
     "                    require(attention.kv_sharing_target_layer_name is None"),
    ("(shape['KV'],16,2*shape['D'])","(shape['KV'],shape['block_tokens'],2*shape['D'])"),
    ("block,offset=divmod(slot,16)","block,offset=divmod(slot,shape['block_tokens'])"),
    ("metadata.block_table[0,100]","metadata.block_table[0,POSITION//shape['block_tokens']]"),
    ("padded_query_rows=int(query.shape[0])-394,defined_current_rows_only=True,fields=fields)",
     "padded_query_rows=int(query.shape[0])-394,defined_current_rows_only=True,fields=fields,actual_contract=observed_contract)"),
    ("                except Exception as error:state['unknown'].append(dict(index=index,stage='input',error=type(error).__name__+': '+str(error)))",
     "                except Exception as error:state['unknown'].append(dict(index=index,stage='input',error=type(error).__name__+': '+str(error),actual_contract=observed_contract))")]
source=Path(prior.__file__).read_text();revised=source
for before,after in changes:
    prior.require(revised.count(before)==1,'Exactly one cache-observer repair seam '+before)
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
prior.require(inverse==source,'Complete observer inverse; original delegates/returns/math preserved')
namespace=dict(__file__=__file__,__name__='private_depth_observer_hybrid_pages')
exec(compile(ast.parse(revised),__file__+':actual_hybrid_pages','exec'),namespace)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
