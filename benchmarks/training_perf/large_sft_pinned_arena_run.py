"""Storage-only pilot: place compressed roots in shared pinned256MiB slabs."""
import inspect
import linecache
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_lossless_boundary_run as parent
    from . import large_sft_pinned_arena as arena
except ImportError:
    import large_sft_lossless_boundary_run as parent
    import large_sft_pinned_arena as arena

base = parent.base
POOLS = {}
RESTORED = {}
SEAMS = (
    ('    ROWS.append(row)\n','    ROWS.append(row)\n    row["objective"] = (len(ROWS)-1)//60\n'),
    ("        host = torch.empty_like(encoded,device='cpu',pin_memory=True)\n        host.copy_(encoded,non_blocking=False)\n",
     '        host = _store(torch,encoded,row)\n'),
    ('        return codec.decode(torch,host.to(device=device,non_blocking=True),metadata)\n',
     '        return codec.decode(torch,_restore(torch,host,device,row),metadata)\n'))


def store(torch,encoded,row):
    objective = row['objective']
    if objective not in POOLS:
        POOLS[objective] = arena.PinnedArena(torch)
        RESTORED[objective] = []
    return POOLS[objective].store(encoded)


def restore(torch,pieces,device,row):
    objective = row['objective']
    result = arena.load(torch,pieces,device)
    RESTORED[objective].append(row['layer'])
    assert len(RESTORED[objective]) <= 60
    if len(RESTORED[objective]) == 60:
        assert RESTORED[objective] == list(reversed(range(60)))
        POOLS[objective].release()
    return result


def transform(source):
    changed = source
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == source
    return changed


def make_boundary():
    source = transform(inspect.getsource(parent.boundary.__wrapped__))
    name = __file__+':boundary_arena'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    namespace = {**vars(parent),'_store':store,'_restore':restore}
    exec(compile(source,name,'exec'),namespace)
    return namespace['boundary']


boundary = make_boundary()


def scheduler(module):
    selected = parent.scheduler(module)
    original = selected.checkpoint_function
    changed = FunctionType(original.__code__,{**original.__globals__,'_compressed_boundary':boundary},
        original.__name__,original.__defaults__,original.__closure__)
    changed.__kwdefaults__ = original.__kwdefaults__
    selected.checkpoint_function = changed
    return selected


make_run = FunctionType(parent.make_run.__code__,{**vars(parent),'scheduler':scheduler},'make_run')


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert set(POOLS) == set(RESTORED) == {0,1,2}
        assert all(pool.released for pool in POOLS.values())
        return result
    finally:
        base.write(output/f'rank{os.environ["LOCAL_RANK"]}.pinned-arena.json',dict(
            schema='large_sft_pinned_arena_model_v1',objectives={str(i):pool.report() for i,pool in POOLS.items()},
            restored_layers=RESTORED,host_allocator=__import__('torch').cuda.memory.host_memory_stats(),
            arithmetic_changed=False))


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['pinned_root_arena'] is True and plan['pinned_slab_bytes'] == arena.SLAB_BYTES
    screens = plan['pinned_arena_closed_screens']
    assert len(screens) == 2
    for record in screens:
        assert base.sha(record['path']) == record['sha256']
        assert base.sha(record['receipt_path']) == record['receipt_sha256']
        receipt = base.read(record['receipt_path'])
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt.get('timed_out')
        result = base.read(record['path'])
        assert result['passed'] and len(result['trials']) == 6
        assert all(t['eight_distinct_roots_all_bits_equal'] for t in result['trials'])
        original = [t['active_pinned_bytes_for_roots'] for t in result['trials'] if t['mode']=='original_per_root']
        pooled = [t['active_pinned_bytes_for_roots'] for t in result['trials'] if t['mode']=='compressed_shared_slabs']
        assert len(original) == len(pooled) == 3 and all(x>0 for x in original+pooled)
        assert max(pooled)/min(original) <= .65
        source = str(Path(arena.__file__).absolute())
        assert result['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    assert {base.read(r['path'])['physical_gpu'] for r in screens} == {2,5}
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
