"""Same paired cost screen with the actual SFT's lazy NCCL group setup."""
import inspect

import small_sft_head_pair_probe as parent


if __name__ == '__main__':
    source=inspect.getsource(parent.main)
    edits=[
        ("dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(seconds=120))",
         "dist.init_process_group('nccl',timeout=timedelta(seconds=120))"),
        ('report=dict(rank=rank,',"report=dict(group_initialization='lazy_like_SFT',rank=rank,"),
    ]
    changed=source
    for before,after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact original paired cost probe required')
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    if inverse!=source:
        raise ValueError('Lazy NCCL probe source inverse failed')
    scope={**vars(parent),'__doc__':__doc__}
    exec(compile(changed,__file__+':lazy','exec'),scope)
    scope['main']()
