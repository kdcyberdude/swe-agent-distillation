"""Prepared native/backward-only/native bracket; require resource/numerical admission."""
import inspect as inspect_source
from pathlib import Path

import small_sft_head_pair_model_bracket as parent


source = inspect_source.getsource(parent.inspect)
before = '((2*n,3*n) if rank in (2,3,4) else (3*n,2*n))'
after = '((3*n,n) if rank in (2,3,4) else (n,3*n))'
assert source.count(before) == 1
source = source.replace(before,after,1)
scope = vars(parent).copy()
exec(compile(source,__file__+':backward-packet-inspector','exec'),scope)
inspect = scope['inspect']


def controller(source):
    changed = parent.controller(source)
    before,after = "'small_sft_head_pair_model_run.py'","'small_sft_head_pair_streamed_model_run.py'"
    assert changed.count(before) == 1
    return changed.replace(before,after,1)


if __name__ == '__main__':
    scope = {**vars(parent.parent),'__name__':'__main__','__file__':__file__,'__doc__':__doc__,'inspect':inspect}
    exec(compile(controller(Path(parent.parent.__file__).read_text()),__file__+':controller','exec'),scope)
