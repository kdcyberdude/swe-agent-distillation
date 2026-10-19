"""Held reuse of one exact unused gate/up output slice within one input tile."""
import ast
from contextlib import contextmanager
import hashlib
from pathlib import Path

NATIVE_SHA='0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'
CAP=44040192
BEFORE='    return value[..., start:stop].contiguous()'
AFTER='    return _unused_sibling(value, inputs, spec, start, stop)'


def require(value,message):
    if not value:raise ValueError(message)


def fork_source(source):
    require(source.count(BEFORE)==1 and AFTER not in source,'Exact original native output slice seam')
    changed=source.replace(BEFORE,AFTER,1)
    require(changed.replace(AFTER,BEFORE,1)==source,'Entire original native source inverse')
    ast.parse(changed);return changed


def function_source(source):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_native_forward')
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def identity(value):
    return (id(value),value.untyped_storage().data_ptr(),value.data_ptr(),value.storage_offset(),
        tuple(value.shape),tuple(value.stride()),value._version,str(value.dtype),str(value.device))


@contextmanager
def sibling_output_reuse(native,enabled):
    """The caller explicitly brackets each gate/up tile; no activation crosses it."""
    path=Path(native.__file__);source=path.read_text()
    require(hashlib.sha256(source.encode()).hexdigest()==NATIVE_SHA,'Exact original native arithmetic source')
    original=native._native_forward;expected=None
    stats=dict(enabled=enabled,logical_slice_calls=0,full_group_GEMMs=0,sibling_hits=0,
        input_guard_misses=0,source_guard_failures=0,lifecycles=0,maximum_retained_sibling_bytes=0,
        source_inverse=True,original_native_source_sha256=NATIVE_SHA,methods_restored=False,
        retained_cache_empty_after_close=False,actual_input_pairs=[],input_pairs_checked=0,same_input_pairs=0,
        interrupted_lifecycles=0,completed_lifecycles=0,interrupted_call_counts={},new_VJP_arithmetic=False)
    state=dict(active=False,generation=0,calls=0,first=None,key=None,value=None,version=None,slice=None)

    def clear():state.update(key=None,value=None,version=None,slice=None)

    def begin(group,inputs):
        nonlocal expected
        require(not state['active'] and state['value'] is None,'Previous tile closed before next generation')
        expected=(group['path'],tuple(group['stems']),(43008,5376))
        state.update(active=True,generation=state['generation']+1,calls=0,first=None)
        stats['lifecycles']+=1

    def end(interrupted=False):
        require(state['active'],'A real MLP tile generation must be active')
        if interrupted:
            stats['interrupted_lifecycles']+=1
            count=str(state['calls']);stats['interrupted_call_counts'][count]=stats['interrupted_call_counts'].get(count,0)+1
        else:
            require(state['calls']==2,'Exactly two original sibling slices per complete lifecycle')
            stats['completed_lifecycles']+=1
        clear();state['active']=False

    def capture(value,inputs,spec,start,stop):
        result=value[...,start:stop].contiguous()
        if enabled and state['calls']==1:
            first,last=((21504,43008) if (start,stop)==(0,21504) else (0,21504))
            sibling=value[...,first:last].contiguous()
            require(not sibling.requires_grad and sibling.grad_fn is None,'Only detached native base output')
            size=sibling.numel()*sibling.element_size()
            require(0<size<=CAP,'Only one unused sibling <=44,040,192B; full transient originalY is88,080,384B')
            state.update(value=sibling,version=identity(sibling),slice=(first,last))
            stats['maximum_retained_sibling_bytes']=max(stats['maximum_retained_sibling_bytes'],size)
        return result

    fork=fork_source(source)
    namespace={**vars(native),'_unused_sibling':capture,
        '_native_prepared':lambda *args:native._native_prepared(*args)}
    exec(compile(function_source(fork),str(Path(__file__).resolve())+':original_slice_inverse','exec'),namespace)
    full_forward=namespace['_native_forward'] if enabled else original
    stats['executed_native_fork_sha256']=hashlib.sha256(fork.encode()).hexdigest() if enabled else NATIVE_SHA

    def forward(inputs,spec):
        if not state['active']:return original(inputs,spec)  # q/k/v/o/down unchanged.
        if hashlib.sha256(path.read_bytes()).hexdigest()!=NATIVE_SHA:
            clear();stats['source_guard_failures']+=1;raise ValueError('Frozen native source drift')
        require(state['active'],'Explicit current tile generation required')
        valid=((spec['path'],tuple(spec['group_stems']),tuple(spec['group_shape']))==expected
            and tuple(spec['shape'])==(21504,5376)
            and tuple(spec['output_slice']) in ((0,21504),(21504,43008))
            and native.checkpoint_stat(spec['path'])==tuple(spec['checkpoint_stat'])
            and inputs.device.type=='cuda' and str(inputs.dtype)=='torch.bfloat16'
            and 0<inputs.shape[-2]<=1024)
        if not valid:
            clear();raise ValueError('Exact immutable selected checkpoint/device/group/slice/input')
        stamp=identity(inputs);key=(state['generation'],expected,stamp)
        state['calls']+=1;stats['logical_slice_calls']+=1
        require(state['calls']<=2,'No additional projection in a sibling-only generation')
        if state['calls']==1:state['first']=dict(input_identity=stamp,slice=tuple(spec['output_slice']))
        else:
            same=state['first']['input_identity']==stamp;stats['input_pairs_checked']+=1;stats['same_input_pairs']+=int(same)
            if len(stats['actual_input_pairs'])<12:stats['actual_input_pairs'].append(dict(generation=state['generation'],group=expected,first=state['first'],
                second=dict(input_identity=stamp,slice=tuple(spec['output_slice'])),same_input=same))
        if enabled and state['value'] is not None:
            if state['key']==key and state['slice']==tuple(spec['output_slice']):
                if identity(state['value'])!=state['version']:
                    clear();raise ValueError('Cached sibling immutable version/layout')
                value=state['value'];clear();stats['sibling_hits']+=1;return value
            clear();stats['input_guard_misses']+=1
        state['key']=key;stats['full_group_GEMMs']+=1
        return full_forward(inputs,spec)

    native._native_forward=forward
    try:yield stats,begin,end
    finally:
        clear();state['active']=False;native._native_forward=original
        stats['methods_restored']=native._native_forward is original
        stats['retained_cache_empty_after_close']=state['value'] is None
        require(stats['methods_restored'] and stats['retained_cache_empty_after_close'],'Strict original method/sibling cache cleanup')
