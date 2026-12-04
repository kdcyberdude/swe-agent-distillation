"""Original continuous controller selecting only the qualified residual/RMS worker."""
import inspect

import small_sft62_sustained as parent
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(inspect.getsource(parent.main), [
        ("str(HERE/'small_sft62_sustained_worker.py')",
         "str(HERE/'small_sft62_residual_observed_worker.py')"),
    ])
    scope = dict(parent.main.__globals__)
    exec(compile(source, __file__+':controller', 'exec'), scope)
    scope['main']()
