"""Fixed cache42-to41 trial after the v4 model remained below50percent MFU.

Retain the global47 cache and original integer codec, roots, streams and math.
Actual roots, gradients and allocator peaks still need model qualification.
"""
import inspect

try:
    from . import large_sft_global47_cache as parent
except ImportError:
    import large_sft_global47_cache as parent

roots=parent.roots
mixed=parent.mixed
static=parent.static


def extend(source,count):
    before='index==47';after='index in (41,47)'
    assert source.count(before)==count
    changed=source.replace(before,after);assert changed.replace(after,before)==source
    return changed


def global_source():return extend(parent.global_source(),2)
def stage_source():return extend(parent.stage_source(),1)


def swap(indices):
    assert len(set(indices))==len(indices)
    assert tuple(sorted(set(indices)&set(range(41,48))))==(42,43,44,45,47)
    return tuple(sorted((set(indices)-{42})|{41}))


def binding_source():
    return parent.replace(inspect.getsource(parent.binding.__wrapped__),[
        ("proof['global_MLP_cache_allowlist']=[47]","proof['global_MLP_cache_allowlist']=[41,47]")])


scope={**parent.binding.__wrapped__.__globals__,'__file__':__file__,'global_source':global_source,'stage_source':stage_source}
exec(compile(binding_source(),__file__+':same_binding_two_fixed_global_sites','exec'),scope)
binding=scope['binding']
