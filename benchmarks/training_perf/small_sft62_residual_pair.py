"""Original matched17 two-seed cost/quality controller with the RMS producer."""
import inspect

import small_sft62_pair as parent
from small_sft62_sustained_worker import replace_exact


def train_source():
    return replace_exact(inspect.getsource(parent.train), [
        ("str(HERE/'small_sft62_pair_worker.py')",
         "str(HERE/'small_sft62_residual_aux_worker.py'), '--task', 'pair'"),
    ])


if __name__ == '__main__':
    scope = dict(parent.train.__globals__)
    exec(compile(train_source(), __file__+':train', 'exec'), scope)
    parent.train = scope['train']
    parent.main()
