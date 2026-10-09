"""Default-unused lifetime-only reuse of original immutable CPU input layouts."""
import ast
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys

NATIVE_SHA='0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
CAP=16535715840
GROUPS=240
EVICT='''        if _CPU_INPUT_LAYOUT_CACHE:
            _METRICS['CPU_input_layer_evictions'] += 1
        _CPU_INPUT_LAYOUT_CACHE.clear()
        _METRICS['CPU_input_layout_bytes'] = 0
'''
KEEP='        # Immutable original input orientations survive layer transitions.\n'
OLD_LIMIT="    require(_METRICS['CPU_input_layout_bytes'] + size <= CPU_LIMIT_BYTES,\n"
NEW_LIMIT=f"    require(_METRICS['CPU_input_layout_bytes'] + size <= {CAP},\n"

def require(value,message):
    if not value:raise RuntimeError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fork_source(source):
    require(source.count(EVICT)==source.count(OLD_LIMIT)==1,'Exact original layout lifetime/cap seams')
    changed=source.replace(EVICT,KEEP,1).replace(OLD_LIMIT,NEW_LIMIT,1)
    require(changed.replace(NEW_LIMIT,OLD_LIMIT,1).replace(KEEP,EVICT,1)==source,'Entire native source byte inverse')
    ast.parse(changed);return changed

def layout_function_source(source):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_cpu_input_layout')
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])

def identity(pair):
    return tuple((id(v),v._version,tuple(v.shape),tuple(v.stride()),v.storage_offset(),str(v.dtype),str(v.device)) for v in pair)

@contextmanager
def input_layout_reuse(native,enabled):
    require(sha(native.__file__)==NATIVE_SHA,'Exact qualified current native source')
    stats=dict(enabled=enabled,scope='all240_immutable_original_CPU_input_layouts' if enabled else 'original_one_current_layer',cap_bytes=CAP if enabled else native.CPU_LIMIT_BYTES,
               full_native_source_inverse=True,new_collectives=0,new_CUDA_streams=0,new_CUDA_synchronizations=0,new_repack_arithmetic=False,
               maximum_CPU_layout_bytes=0,maximum_entries=0,immutable_versions_unchanged=True,methods_restored=False,owned_cache_empty_after_close=None,
               cache_cleanup_owner='candidate_context' if enabled else 'original_native_lifecycle')
    if not enabled:
        stats.update(maximum_CPU_layout_bytes=None,maximum_entries=None,immutable_versions_unchanged=None)
        try:yield stats
        finally:stats['methods_restored']=True
        return
    require(not native._CPU_INPUT_LAYOUT_CACHE and native._CPU_INPUT_LAYOUT_LAYER is None and not native._GPU_CACHE
            and not native._CPU_CACHE and native._METRICS['native_forward_calls']==0,'Install before original native/cache factory use')
    original_layout,original_readout=native._cpu_input_layout,native.cache_readout
    source=fork_source(Path(native.__file__).read_text());stats['executed_native_layout_fork_sha256']=hashlib.sha256(source.encode()).hexdigest()
    exec(compile(layout_function_source(source),str(Path(__file__).resolve())+':original_layout_inverse','exec'),vars(native))
    lifetime_layout=native._cpu_input_layout;identities={}
    def layout(spec):
        require(native._CPU_INPUT_LAYOUT_CACHE_ENABLED and not native._CPU_PREPARED_MIRROR_ENABLED,'Original gpu_only/layer selector remains enabled')
        key=(spec['path'],spec['group_stems'],spec['group_shape']);hit=key in native._CPU_INPUT_LAYOUT_CACHE
        if hit:require(identity(native._CPU_INPUT_LAYOUT_CACHE[key])==identities[key],'Immutable input-layout alias/version before reuse')
        pair=lifetime_layout(spec)
        if hit:require(identity(pair)==identities[key],'Exact input-layout object reused')
        else:identities[key]=identity(pair)
        require(len(native._CPU_INPUT_LAYOUT_CACHE)<=GROUPS and 0<=native._METRICS['CPU_input_layout_bytes']<=CAP,'Exact all240 residency bounds')
        stats['maximum_CPU_layout_bytes']=max(stats['maximum_CPU_layout_bytes'],native._METRICS['CPU_input_layout_bytes'])
        stats['maximum_entries']=max(stats['maximum_entries'],len(native._CPU_INPUT_LAYOUT_CACHE))
        return pair
    def readout():
        return {**original_readout(),'CPU_input_layout_scope':stats['scope'],'CPU_input_layout_limit_bytes':CAP,'immutable_CPU_layout_reuse':dict(stats)}
    native._cpu_input_layout,native.cache_readout=layout,readout
    try:yield stats
    finally:
        failing=sys.exc_info()[0] is not None
        try:
            unchanged=all(identity(pair)==identities[key] for key,pair in native._CPU_INPUT_LAYOUT_CACHE.items())
            stats['immutable_versions_unchanged']=unchanged;stats['cache_before_close']=original_readout()
            if not failing:require(unchanged,'Original CPU input-layout values mutated during training')
        finally:
            native._CPU_INPUT_LAYOUT_CACHE.clear();native._CPU_INPUT_LAYOUT_LAYER=None;native._METRICS['CPU_input_layout_bytes']=0
            native._cpu_input_layout,native.cache_readout=original_layout,original_readout
            stats['methods_restored']=native._cpu_input_layout is original_layout and native.cache_readout is original_readout
            stats['owned_cache_empty_after_close']=not native._CPU_INPUT_LAYOUT_CACHE and native._CPU_INPUT_LAYOUT_LAYER is None
            require(stats['methods_restored'] and stats['owned_cache_empty_after_close'],'Restore original functions and release owned CPU inputs')
