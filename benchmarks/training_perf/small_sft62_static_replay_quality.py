"""Original cold matched17/two-seed heldout evaluation of static replay support."""
import json
import os
from pathlib import Path

import small_sft62_all_rms_quality as original


def train_source():
    source = original.placement.train_source()
    before,after = 'small_sft62_all_rms_aux_worker.py','small_sft62_static_replay_aux_worker.py'
    if source.count(before) != 1: raise ValueError('Original matched17 producer seam required')
    return source.replace(before,after,1)


def support_proofs(output):
    proofs = [json.loads((output/f'rank{rank}.static-replay.json').read_text()) for rank in range(6)]
    if any(not r['passed'] or r['layers'] != list(range(15,35)) or r['calls'] != 60*18
           or r['hot_host_reads'] != 0 or not r['full_three_gradient_GEMMs_retained'] for r in proofs):
        raise ValueError('Every actual matched17 wide chunk and zero-support guard required')
    return proofs


if __name__ == '__main__':
    scope = dict(original.placement.original.main.__globals__,_quality_accepts=original.quality_accepts)
    exec(compile(train_source(),__file__+':train','exec'),scope)
    native = scope['train']
    def train(mode,seed,output,extension,cores,descriptors,deadline):
        case,descriptor = native(mode,seed,output,extension,cores,descriptors,deadline)
        try:
            if mode == 'current': case['static_replay_support'] = support_proofs(output)
            return case,descriptor
        except BaseException:
            os.close(descriptor)
            raise
    scope['train'] = train
    exec(compile(original.main_source(),__file__+':quality','exec'),scope)
    scope['main']()
