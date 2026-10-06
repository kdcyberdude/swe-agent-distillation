"""Preserved capacity parent; explicit corrected owner worker in fresh children."""
import ast
import inspect
from types import FunctionType

import launch_V6_nonzero_short_combined_capacity_parent_v1 as _capacity_owner_parent_v2
for name,value in _capacity_owner_parent_v2.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _capacity_owner_parent_v2.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _capacity_owner_parent_v2.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import V6_nonzero_short_combined_capacity_worker_v2 as worker

WORKER=Path(worker.__file__);PACKET=worker.CAPACITY_PACKET
_validate_v2=ast.parse(inspect.getsource(_capacity_owner_parent_v2.validate_manifest_without_writing))
_validate_changes_v2=0
for node in ast.walk(_validate_v2):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and 'import V6_nonzero_short_combined_capacity_worker_v1 as worker' in node.value:
        node.value=node.value.replace('import V6_nonzero_short_combined_capacity_worker_v1 as worker',
            'import V6_nonzero_short_combined_capacity_worker_v2 as worker');_validate_changes_v2+=1
c.require(_validate_changes_v2==1,'Only exact fresh CPU child import changes')
exec(compile(ast.fix_missing_locations(_validate_v2),__file__,'exec'),globals())

if __name__=='__main__':main()
