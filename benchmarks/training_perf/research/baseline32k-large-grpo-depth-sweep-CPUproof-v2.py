"""Actual installed hybrid-page unifier plus original all60 observer CPU protocol."""
import ast
import inspect
from pathlib import Path
prior=__import__('baseline32k-large-grpo-depth-sweep-CPUproof-v1')
root=__import__('baseline32k-large-grpo-depth-sweep-root-v2')
observer=__import__('baseline32k-large-grpo-depth-sweep-observer-v2')
def installed_hybrid_pages(torch):
    for name in ('install','uninstall','run_native','KV_run','host_run'):
        actual=getattr(root.native,name);previous=getattr(root.native.depth_prior,name)
        root.require(actual.__code__==previous.__code__ and actual.__globals__ is vars(root.native),
            'Actual whole depth callback code and new runtime namespace '+name)
    for name in ('validate','execute','main'):
        actual=getattr(root.controller,name);previous=getattr(root.controller.depth_prior,name)
        root.require(actual.__code__==previous.__code__ and actual.__globals__ is vars(root.controller)
            and actual.__globals__['runtime'] is root.native,'Actual controller90-second/body/entry routes '+name)
    from vllm.v1.kv_cache_interface import FullAttentionSpec,SlidingWindowSpec,compute_layer_kv_cache_shape_bytes
    from vllm.v1.core.kv_cache_utils import unify_kv_cache_spec_page_size
    local=SlidingWindowSpec(block_size=16,num_kv_heads=16,head_size=256,dtype=torch.bfloat16,sliding_window=1024)
    full=FullAttentionSpec(block_size=16,num_kv_heads=4,head_size=512,dtype=torch.bfloat16)
    changed=unify_kv_cache_spec_page_size(dict(local=local,global_attention=full))
    root.require(local.page_size_bytes==262144 and full.page_size_bytes==131072
        and changed['local'].block_size==16 and changed['global_attention'].block_size==32
        and changed['global_attention'].page_size_bytes==262144,
        'Actual installed page unifier preserves local16 and doubles global physical token page to32')
    physical=compute_layer_kv_cache_shape_bytes(changed['global_attention'],51,32)
    root.require(tuple(physical)==(51,4,32,2048),'Actual native logical byte shape: global BF16K512+V512/32tokens/fourheads')
    retained=(root.FAILED_NATIVE/'log.txt').read_text()
    root.require('kv cache group sizes [16, 16, 16, 16, 16, 32]' in retained,
        'Actual failed native1 manager-group metadata agrees with source-derived local/global page sizes')
changes=[
    ('root.prior.import_closure(__file__)', 'root.source_paths()-{root.PROOF}'),
    ('root.prior.original_admit_native.__code__, root.native_strings','root.origin.original_admit_native.__code__, root.native_strings'),
    ("    check(not torch.cuda.is_initialized(), 'Real CPU tensors only; no CUDA initialized')",
     "    check(not torch.cuda.is_initialized(), 'Real CPU tensors only; no CUDA initialized');_installed_hybrid_pages(torch)"),
    ("caches = {D:torch.arange(101*16*KV*2*D,dtype=torch.int64).remainder(251).to(torch.bfloat16)\n        .reshape(101,16,KV,2*D).transpose(1,2) for D,KV in ((256,16),(512,4))}",
     "caches = {D:torch.arange(pages*bs*KV*2*D,dtype=torch.int64).remainder(251).to(torch.bfloat16)\n        .reshape(pages,bs,KV,2*D).transpose(1,2) for D,KV,bs,pages in ((256,16,16,101),(512,4,32,51))}"),
    ("    metadata.slot_mapping[393] = int(blocks[0,100])*16+9",
     "    metadata.slot_mapping[393] = int(blocks[0,100])*16+9\n"
     "    metadatas={256:metadata,512:S(**vars(metadata))};global_blocks=torch.arange(50,-1,-1,dtype=torch.int32).reshape(1,51)\n"
     "    metadatas[512].block_table=global_blocks;metadatas[512].slot_mapping=metadata.slot_mapping.clone()\n"
     "    metadatas[512].slot_mapping[393]=int(global_blocks[0,50])*32+9"),
    ("        k[393] = caches[D][int(blocks[0,100]),:,9,:D]\n        v[393] = caches[D][int(blocks[0,100]),:,9,D:]",
     "        bs=16 if D==256 else 32;block=int(metadatas[D].block_table[0,1609//bs])\n"
     "        k[393] = caches[D][block,:,9,:D]\n        v[393] = caches[D][block,:,9,D:]"),
    ("a=layer.self_attn.attn;q,k,v,out=operands[observer.geometry(index)['D']]",
     "a=layer.self_attn.attn;D=observer.geometry(index)['D'];q,k,v,out=operands[D];metadata=metadatas[D]"),
    ("caches[512][blocks[0,torch.arange(1610)//16].long(),:,torch.arange(1610)%16,:]",
     "caches[512][global_blocks[0,torch.arange(1610)//32].long(),:,torch.arange(1610)%32,:]"),
    ("row['attended_layout']['actual_blocks']==list(range(100,-1,-1))",
     "row['attended_layout']['actual_blocks']==list(range(50,-1,-1))"),
    ("'Exact reversed101 physical pages, current1609 and only defined global1610 keys'",
     "'Exact reversed51 physical32-token pages, current1609/offset9 and only defined global1610 keys'"),
    ('global101_pages_1610_positions_CPU_checked=True',
     'global51_pages_32tokens_1610_positions_CPU_checked=True,actual_installed_page_unifier_CPU_checked=True')]
source=inspect.getsource(prior.main);revised=source
for before,after in changes:
    root.require(revised.count(before)==1,'One exact prior CPU geometry/receipt seam '+before[:80])
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
root.require(inverse==source,'Complete CPU proof inverse; original v8 registry/Q/cleanup/codec protocol preserved')
if __name__=='__main__':
    namespace=dict(vars(prior),__file__=__file__,root=root,observer=observer,_installed_hybrid_pages=installed_hybrid_pages)
    exec(compile(ast.parse(revised),__file__+':actual_hybrid_cache_pages','exec'),namespace)
    namespace['main']()
