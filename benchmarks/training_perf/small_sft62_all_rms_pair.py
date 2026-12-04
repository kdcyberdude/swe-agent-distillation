"""Original seed7/11 matched17 controller selecting the all-six RMS producer."""
import inspect

import small_sft62_pair as original
from small_sft62_sustained_worker import replace_exact


def train_source():
    return replace_exact(inspect.getsource(original.train), [
        ("str(HERE/'small_sft62_pair_worker.py')",
         "str(HERE/'small_sft62_all_rms_aux_worker.py'), '--task', 'pair'")])


if __name__ == '__main__':
    scope = dict(original.train.__globals__)
    exec(compile(train_source(),__file__+':train','exec'),scope)
    original.train = scope['train']
    original.main()
