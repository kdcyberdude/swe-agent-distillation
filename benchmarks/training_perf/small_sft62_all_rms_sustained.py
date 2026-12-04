"""Original continuous controller selecting only the all-six RMS worker."""
import inspect

import small_sft62_sustained as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(inspect.getsource(original.main), [
        ("str(HERE/'small_sft62_sustained_worker.py')",
         "str(HERE/'small_sft62_all_rms_observed_worker.py')")])


if __name__ == '__main__':
    scope = dict(original.main.__globals__)
    exec(compile(source(),__file__+':controller','exec'),scope)
    scope['main']()
