"""Default-off shared-KV metadata correction; native allocation/sampling unchanged."""
import ast, hashlib
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-warmup-recovery-resume-20261011-runtime-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=2963 or hashlib.sha256(_raw).hexdigest()!='82dd717aa8ce49e7f55e11e6b4a11cf2b40b4156b2d6645353176c9cb389f62e':raise ValueError('Exact frozen warmup runtime')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact warmup final entry')
exec(compile(_tree,str(_physical),'exec'),globals())
# The warmup candidate remains the exact immutable provider; only owned output identities change.
P='grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
_old_provenance=helper_provenance
_cache_sources={
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/utils.py':'0ca3ec6bf4d20076145b7fe64e564962adebedc8f75a856b517ba0b2f2d77acf',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/kv_cache_utils.py':'2666c9f113584e52e7521058efd2c0d9598544559dc942d3a3da87001a3fedf2',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py':'1cf202f1a44d5bc5c3832b70b41507687ecceea3784e67a4f003bc0210d6eecb',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py':'174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce'}

def cache_metadata(runner):
    """Read only scalar/config descriptors, never tensor contents or GPU APIs."""
    cfg=runner.vllm_config;cache=runner.kv_cache_config;cap=4831838208
    groups=[dict(layer_names=list(g.layer_names),spec_class=type(g.kv_cache_spec).__name__,block_size=g.kv_cache_spec.block_size,page_size_bytes=g.kv_cache_spec.page_size_bytes) for g in cache.kv_cache_groups]
    sizes=[t.size for t in cache.kv_cache_tensors]
    valid_sizes=bool(sizes) and all(type(n)is int and n>0 for n in sizes)
    common=sizes[0] if valid_sizes and len(set(sizes))==1 else None
    predicates={
      'scheduler_config':cfg.scheduler_config.max_num_seqs==2 and cfg.scheduler_config.max_num_batched_tokens==1024 and cfg.scheduler_config.async_scheduling is False and cfg.model_config.max_model_len==32768 and cfg.cache_config.kv_cache_memory_bytes==cap,
      'num_blocks_builtin_positive_int':type(cache.num_blocks)is int and cache.num_blocks>0,
      'groups_present':bool(groups),
      'descriptor_sizes_builtin_positive_int':valid_sizes,
      'one_shared_backing_size':common is not None,
      'shared_backing_within_unchanged_cap':common is not None and common<=cap}
    def scalar(value):
        return value if type(value) in (int,str,bool) or value is None else dict(type=type(value).__module__+'.'+type(value).__qualname__,text=str(value)[:160])
    descriptors=[dict(size=scalar(t.size),size_type=type(t.size).__module__+'.'+type(t.size).__qualname__,layers=list(t.layers),layer_stride=scalar(t.layer_stride),block_stride=scalar(t.block_stride),offset=scalar(t.offset),host_resident=scalar(t.host_resident)) for t in cache.kv_cache_tensors]
    actual_config=dict(max_num_seqs=scalar(cfg.scheduler_config.max_num_seqs),max_num_batched_tokens=scalar(cfg.scheduler_config.max_num_batched_tokens),async_scheduling=scalar(cfg.scheduler_config.async_scheduling),max_model_len=scalar(cfg.model_config.max_model_len),kv_cache_memory_bytes=scalar(cfg.cache_config.kv_cache_memory_bytes))
    return dict(schema='grpo31_native_M2_shared_KV_guard_context_v1',pid=os.getpid(),invocation_id=os.environ['INVOCATION_ID'],num_blocks=scalar(cache.num_blocks),num_blocks_type=type(cache.num_blocks).__module__+'.'+type(cache.num_blocks).__qualname__,actual_config=actual_config,groups=groups,descriptor_sizes=[scalar(n) for n in sizes],descriptors=descriptors,descriptor_size_sum_bytes=sum(sizes) if valid_sizes else None,shared_backing_allocation_bytes=common,KV_pool_bytes=cap,predicates=predicates,first_failed_predicate=next((name for name,passed in predicates.items() if not passed),None),memory_accounting='One shared CUDA backing allocation; descriptors/groups may overlay the same bytes',installed_allocator_source_sha256=_cache_sources,no_tensor_contents_read=True)

def cache_export(path,row):
    raw=(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
    require(len(raw)<=65536,'Actual native cache metadata64KiB')
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())

def native_cache_witness(runner):
    if getattr(runner,'_native_M2_cache_exported',False):return
    for rel,sha in _cache_sources.items():frozen(ROOT/rel,sha)
    row=cache_metadata(runner)
    out=Path(os.environ['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST']).parent/'native-M2'
    # Export all exact predicates and descriptor/type context before either require.
    cache_export(out/'initialized-cache-guard-context-v1.json',row)
    require(row['predicates']['scheduler_config'],'Actual original native M2/cache scheduler config')
    require(all(row['predicates'].values()),'Actual initialized bounded native KV tensors/config')
    row.update(schema='grpo31_native_M2_actual_initialized_cache_metadata_v1',allocated_KV_tensor_bytes=row['descriptor_sizes'],max_num_seqs=2,max_num_batched_tokens=1024,max_model_len=32768,actual_free_pool_blocks=None,actual_peak_graph_workspace_bytes=None,actual_fit_qualified=False)
    cache_export(out/'initialized-cache.json',row)
    runner._native_M2_cache_exported=True

def helper_provenance():
    row=_old_provenance()
    row.update(cache_metadata_provider_sha256=digest(_physical.read_bytes()),cache_allocator_source_sha256=_cache_sources,shared_KV_backing_accounting=True)
    return row

# Keep the entire existing postcheck, changing only duplicate-descriptor accounting.
_post_raw=frozen(_prior.with_name('grpo31-native-M2-import-order-recovery-resume-20261011-runtime-v1.py'),'c9ca9b77c9a24d3d60d1260692d3b9473e2c7e66698e5f79a023ad1bd203b39f').decode()
_fn=next(n for n in ast.parse(_post_raw).body if isinstance(n,ast.FunctionDef) and n.name=='postcheck')
_post_before=ast.get_source_segment(_post_raw,_fn)
_before="sum(cache['allocated_KV_tensor_bytes'])<=4831838208"
_after="cache['allocated_KV_tensor_bytes'] and all(type(n)is int and n>0 for n in cache['allocated_KV_tensor_bytes']) and len(set(cache['allocated_KV_tensor_bytes']))==1 and cache['shared_backing_allocation_bytes']==cache['allocated_KV_tensor_bytes'][0]<=4831838208 and all(cache['predicates'].values()) and cache['installed_allocator_source_sha256']==_cache_sources"
require(_post_before.count(_before)==1,'One exact downstream KV accounting seam')
_post_after=_post_before.replace(_before,_after)
require(_post_after.replace(_after,_before)==_post_before,'Whole postcheck inverse except shared backing accounting')
exec(compile(_post_after,str(_physical)+':shared_KV_postcheck','exec'),globals())
if __name__=='__main__':print('DEFAULT_OFF_SHARED_KV_METADATA_ROOT_AUTHORITY_REQUIRED')
