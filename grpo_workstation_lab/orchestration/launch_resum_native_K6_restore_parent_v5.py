"""Thin current-geometry restore entry with exact fresh worker bindings."""
import ast
import copy
from types import FunctionType

import launch_resum_native_K6_restore_parent_v4 as _current_geometry_restore_parent_v4
for name,value in _current_geometry_restore_parent_v4.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _current_geometry_restore_parent_v4.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _current_geometry_restore_parent_v4.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import launch_resum_native_K6_update_parent_v6 as update
import resum_native_K6_restore_only_v4 as worker
import native_V6_short_CPU_cache_source_compatibility_v2 as profile

WORKER=Path(worker.__file__);PARENT_PACKET=profile.PACKET
_current_geometry_validate=copy.deepcopy(_current_geometry_restore_parent_v4._restore_profile_validate_tree)
_restore_child_binding_changes=0
for node in ast.walk(_current_geometry_validate):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and 'import resum_native_K6_restore_only_v3 as restore' in node.value:
        node.value=node.value.replace('import resum_native_K6_restore_only_v3 as restore','import resum_native_K6_restore_only_v4 as restore')
        _restore_child_binding_changes+=1
c.require(_restore_child_binding_changes==1,'Only exact fresh CPU restore child import may change')
exec(compile(ast.fix_missing_locations(_current_geometry_validate),__file__,'exec'),globals())

if __name__=='__main__':main()
