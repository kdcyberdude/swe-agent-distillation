"""Bind enlarged capacity in every compiled guard, retaining identical queries/events."""
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('small_sft50_layer_observer.py')
s=importlib.util.spec_from_file_location('sft50_layer_capacity_parent',p);base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
query=base.query
# Earlier source transforms copied globals, keeping the then-current POLICY
# object. Updating only query.POLICY leaves those begin/publish guards at16K.
functions=[*vars(query.Observer).values(),base.base.original_publish,base.base.original_close]
for function in functions:
    policy=getattr(function,'__globals__',{}).get('POLICY')
    if isinstance(policy,dict):policy.update(query.POLICY)
assert query.Observer.begin.__globals__['POLICY']['maximum_events']==65536
assert base.base.original_publish.__globals__['POLICY']['maximum_events']==65536
Observer=base.Observer
