"""Native current N1 controller with strict reverse counts and compact export."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}'); raise SystemExit
import os
os.environ['NUMEXPR_MAX_THREADS'] = '4'
os.environ['NUMEXPR_NUM_THREADS'] = '4'
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
OLD = 'sft31-current-first-local-attention-reference-resume-20261011-'
PREFIX = 'sft31-astra-reverse-prefetch-resume-20261011-'
_path = HERE / (OLD + 'controller-v1.py')
_scope = {'__name__': 'reverse_frozen_current_controller', '__file__': str(_path)}
exec(compile(_path.read_bytes(), str(_path), 'exec'), _scope)
_source = _scope['_compiled'].replace(OLD, PREFIX).replace('rank{i}.attention.json', 'rank{i}.reverse.json')
_before = "    namespace={**vars(base),'worker':base.worker}"
_after = '''    worker.require_reverse(plan)
    native_worker = SimpleNamespace(**vars(base.worker))
    native_worker.counts = lambda n: worker.reverse_counts(base.worker.counts(n))
    namespace={**vars(base),'worker':native_worker}
    verifier=exact_change(verifier, (
        ("and record['forward_only'] and record['cap_bytes_per_rank'] == worker.CAP,",
         "and record['forward_only'] is False and record['backward_prefetch'] is True and record['cap_bytes_per_rank'] == worker.CAP,"),
        ("== 2 * c['raw_gathers'] + n + 1",
         "== 2 * c['raw_gathers'] + 2 * (n + 1)"),
        ("and protocol['FSDP_Work_waits_started'] == protocol['FSDP_Work_waits_returned']",
         "and protocol['reverse_first_backward_started'] == protocol['reverse_first_backward_returned'] == 2\\n                and protocol['FSDP_Work_waits_started'] == protocol['FSDP_Work_waits_returned']")))'''
if _source.count(_before) != 1:
    raise ValueError('Exact current N1 controller namespace seam')
_source = _source.replace(_before, _after, 1)
_source = _source.replace('FIRST_LOCAL_ATTENTION_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD',
                          'REVERSE_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD')
exec(compile(_source, __file__ + ':current_native_N1_reverse_controller', 'exec'), globals())
