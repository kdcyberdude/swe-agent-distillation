"""Original conservative byte integration with a declared100ms cadence."""
import inspect
from pathlib import Path

import small_sft62_all_rms_counters as original

HERE = Path(__file__).parent
prefix = original.observer.load(HERE/'research/small_sft50_counter_windows.py','sft62_pm100_prefix_parent')
source = inspect.getsource(prefix.prefix_records)
if source.count('1000') != 4: raise ValueError('Original fixed-prefix contract changed')
changed = source.replace('1000','100')
if changed.replace('100','1000') != source: raise ValueError('Prefix count inverse failed')
scope = dict(vars(prefix))
exec(compile(changed,__file__+':prefix','exec'),scope)
prefix_records = scope['prefix_records']

source = inspect.getsource(prefix.parent.counter_windows)
before = '    samples = five.validate_raw_five(records)'
if source.count(before) != 1: raise ValueError('Original byte reader seam changed')
source = source.replace(before,'    records = _prefix_records(records)\n'+before,1)
if source.count('10_000_000') != 1: raise ValueError('Original cadence identity changed')
source = source.replace('10_000_000','100_000_000').replace('UUID/10ms PM identity','UUID/100ms PM identity')
scope = dict(vars(prefix.parent),_prefix_records=prefix_records)
exec(compile(source,__file__+':windows','exec'),scope)


def counter_windows(*args,**kwargs):
    result = scope['counter_windows'](*args,**kwargs)
    result['guard_policy'] = dict(initial_complete_samples=1,trailing_complete_samples=100,
        period_ns=100000000,trailing_guard_ns=10000000000,raw_records_retained=True,
        included_timestamps_bit_exact=True,
        scope='Unchanged whole integrated sample byte sums. Boundary-straddling samples only enlarge conservative upper bounds; no interpolation or idle subtraction. Full600/all10minute coverage required.')
    return result
