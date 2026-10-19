"""Actual six documents, including fresh backward peer Q/K/V packing and copies."""
import inspect

import small_sft_head_pair_cohort_probe as parent
from small_sft_head_pair_cohort import replace


def rewrite(source):
    return replace(parent.rewrite(source), [
        ('from small_sft_head_pair_cohort import HeadPair, PAIRS, PARTNERS',
         'from small_sft_head_pair_replay import HeadPair\n    from small_sft_head_pair_cohort import PAIRS, PARTNERS', 1),
        ('All per-head BF16gradients returned before nativeHFsum.',
         'Current backward Q/K/V/G peer payload; forward peer inputs freed after primal. All per-head BF16gradients returned before nativeHFsum.', 1),
    ])


if __name__ == '__main__':
    scope = {**vars(parent.parent.host.parent), '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(parent.parent.host.parent.main)), __file__+':replay', 'exec'), scope)
    scope['main']()
