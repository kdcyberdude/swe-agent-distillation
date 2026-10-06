"""Thin current-geometry update entry; original update and sole-step guards."""
import ast
import copy
from types import FunctionType

import launch_resum_native_K6_update_parent_v5 as _current_geometry_update_v5
for name,value in _current_geometry_update_v5.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _current_geometry_update_v5.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _current_geometry_update_v5.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import native_V6_short_CPU_cache_source_compatibility_v2 as profile

PACKET=PARENT_PACKET=profile.PACKET
LEARNER=G/'adapters/resum_grpo_training_native_value_v6_short_CPU_cache_v2.py'
_current_geometry_ready=copy.deepcopy(_current_geometry_update_v5._ready_profile_tree);_ready_binding_changes=0
for node in ast.walk(_current_geometry_ready):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v6_short_CPU_cache_v1':
                alias.name='resum_grpo_training_native_value_v6_short_CPU_cache_v2';_ready_binding_changes+=1
c.require(_ready_binding_changes==1,'Only exact fresh CPU learner import may change')
exec(compile(ast.fix_missing_locations(_current_geometry_ready),__file__,'exec'),globals())

if __name__=='__main__':main()
