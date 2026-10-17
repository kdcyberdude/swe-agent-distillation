"""Same isolated paired cost screen with singleton batched P2P submission."""
import inspect

import small_sft_head_pair_probe as parent


if __name__ == '__main__':
    source=inspect.getsource(parent.main)
    before='from small_sft_head_pair import HeadPair'
    after='from small_sft_head_pair_batched import HeadPair'
    if source.count(before)!=1:
        raise ValueError('Exact original paired cost probe required')
    changed=source.replace(before,after,1)
    if changed.replace(after,before,1)!=source:
        raise ValueError('Batched P2P probe source inverse failed')
    scope={**vars(parent),'__doc__':__doc__}
    exec(compile(changed,__file__+':batched','exec'),scope)
    scope['main']()
