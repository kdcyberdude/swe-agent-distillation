"""Same actual immutable events/enclosures with a prospective2ms query cadence."""
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('small_sft_util50_projection_observer.py')
spec=importlib.util.spec_from_file_location('projection_2ms_parent',p)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
query=base.query
query.POLICY['interval_seconds']=.002
for function in vars(query.Observer).values():
    policy=getattr(function,'__globals__',{}).get('POLICY')
    if isinstance(policy,dict):policy['interval_seconds']=.002
assert query.Observer.__init__.__globals__['POLICY']['interval_seconds']==.002
Observer=base.Observer
