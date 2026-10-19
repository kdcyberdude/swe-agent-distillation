"""One 21-sample native/host-relay/native operation bracket; full six-GPU lease."""
import inspect

import small_sft_head_pair_probe as parent


EDITS = [
    ('from small_sft_head_pair import HeadPair', 'from small_sft_head_pair_host_relay import HeadPair'),
    ("dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=120))",
     "dist.init_process_group('nccl',timeout=timedelta(seconds=120))"),
    ("    host_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))",
     "    host_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=120))\n    relay_group=dist.new_group([0,2],backend='gloo',timeout=timedelta(seconds=30))"),
    ('pair=HeadPair(torch,dist,group,rank,control,selected)',
     'pair=HeadPair(torch,dist,group,rank,control,selected,host_group=relay_group)'),
    ('for _ in range(7):', 'for _ in range(21):'),
    ('for i in range(7)]', 'for i in range(21)]'),
    ('report=dict(rank=rank,', "report=dict(transport_samples=21,group_initialization='lazy_like_SFT',peer_access=torch.cuda.can_device_access_peer(rank,2 if rank==0 else 0),rank=rank,"),
    ("    finally:\n        for arena in arenas:arena.close()\n        report['external_after_close']=extension.stats()\n        destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n')",
     "    finally:\n        try:pair.close()\n        finally:\n            report['host_relay']=pair.receipt()\n            for arena in arenas:arena.close()\n            report['external_after_close']=extension.stats()\n            destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\\n')"),
]


def rewrite(source):
    changed = source
    for before, after in EDITS:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):
        inverse = inverse.replace(after, before, 1)
    assert inverse == source
    return changed


if __name__ == '__main__':
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)), __file__+':relay', 'exec'), scope)
    scope['main']()
