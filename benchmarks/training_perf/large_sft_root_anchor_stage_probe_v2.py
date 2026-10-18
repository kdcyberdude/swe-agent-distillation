"""Root-anchor stage with compute-owned copy buffers and failure snapshots."""
import inspect
import json
from pathlib import Path

try:
    from . import large_sft_root_anchor_stage_probe as parent
except ImportError:
    import large_sft_root_anchor_stage_probe as parent


def failure(torch,output,binding,error):
    output.mkdir(parents=True,exist_ok=True)
    snapshot=torch.cuda.memory_snapshot() if torch.cuda.is_initialized() else []
    streams={}
    for segment in snapshot:
        row=streams.setdefault(str(segment['stream']),dict(reserved_bytes=0,allocated_bytes=0,active_bytes=0,inactive_bytes=0,largest_inactive_block_bytes=0))
        row['reserved_bytes']+=segment['total_size'];row['allocated_bytes']+=segment['allocated_size'];row['active_bytes']+=segment['active_size']
        for block in segment['blocks']:
            if block['state']=='inactive':
                row['inactive_bytes']+=block['size'];row['largest_inactive_block_bytes']=max(row['largest_inactive_block_bytes'],block['size'])
    data=json.dumps(snapshot,indent=2)
    if len(data)<16*2**20:
        with (output/'root_anchor_failure_memory_snapshot.json').open('x') as file:file.write(data+'\n')
    with (output/'root_anchor_failure.json').open('x') as file:
        json.dump(dict(error_type=type(error).__name__,message=str(error),binding=binding,allocator_streams=streams,
            scope='Failure evidence only; partial hashes do not qualify the cache.'),file,indent=2,allow_nan=False)


def source():
    original=inspect.getsource(parent.main)
    changed=original.replace('import large_sft_root_anchor_cache as anchors','import large_sft_root_anchor_cache_v2 as anchors',1)
    before='    with anchors.binding(debug=True) as binding:worker.run(plan,args.output)'
    after='    binding={}\n    try:\n        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)\n    except BaseException as error:\n        _failure(torch,args.output,binding,error)\n        raise'
    assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed.replace(after,before,1).replace('import large_sft_root_anchor_cache_v2 as anchors','import large_sft_root_anchor_cache as anchors',1)
    assert inverse==original
    assert changed.count("schema='large_sft_root_anchor_stage_debug_v1'")==1
    return changed.replace("schema='large_sft_root_anchor_stage_debug_v1'","schema='large_sft_root_anchor_stage_debug_v2'",1)


scope={**vars(parent),'__file__':__file__,'__doc__':__doc__,'_failure':failure}
exec(compile(source(),__file__+':same_stage_compute_owned_copies','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
