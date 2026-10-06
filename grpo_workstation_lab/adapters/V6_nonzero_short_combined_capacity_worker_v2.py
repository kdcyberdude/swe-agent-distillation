"""Preserved capacity worker; exact coordinator MainPID owner argv boundary."""
import ast
import copy
import inspect
from types import FunctionType

import V6_nonzero_short_combined_capacity_worker_v1 as _capacity_owner_worker_v2
for name,value in _capacity_owner_worker_v2.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _capacity_owner_worker_v2.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _capacity_owner_worker_v2.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import qat_bf16_context32k_backward_v5 as _capacity_ownership_v2

CAPACITY_PACKET=LAB/'reports/V6_nonzero_short_combined_capacity_v2_CPU_candidate.json'

_owner_tree_v2=ast.parse(inspect.getsource(_capacity_ownership_v2.original_owner_gate))
_owner_tree_v2.body[0].name='_coordinator_owner_core_v2'
_owner_command_changes_v2=[]
for node in ast.walk(_owner_tree_v2):
    if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='entry':
        node.value=ast.parse("command.index(manifest['coordinator_command'][0])",mode='eval').body
        _owner_command_changes_v2.append('entry')
    elif isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='allowed':
        node.value=ast.parse("[manifest['coordinator_command']]",mode='eval').body
        _owner_command_changes_v2.append('allowed')
require(_owner_command_changes_v2==['entry','allowed'],'Only original MainPID command derivation may change')
_owner_globals_v2={**_capacity_ownership_v2.__dict__}
exec(compile(ast.fix_missing_locations(_owner_tree_v2),__file__,'exec'),_owner_globals_v2)


def coordinator_owner_gate(manifest,owner):
    command=manifest['command'];entry=command.index(manifest['coordinator_command'][0])
    require(command[entry:]==manifest['coordinator_command'],'Exact capacity coordinator MainPID command required')
    return FunctionType(_owner_globals_v2['_coordinator_owner_core_v2'].__code__,
        {**_owner_globals_v2,'UNIT':manifest['unit'],'RUN_ID':manifest['id']})(manifest,owner)


_owner_header_v2=copy.deepcopy(_capacity_owner_worker_v2._owned_tree)
_owner_header_changes_v2=0
for index,node in enumerate(_owner_header_v2.body[0].body):
    if isinstance(node,ast.Expr) and ast.unparse(node).startswith('FunctionType(ownership.original_owner_gate.__code__'):
        _owner_header_v2.body[0].body[index]=ast.parse('coordinator_owner_gate(manifest,owner)').body[0]
        _owner_header_changes_v2+=1
require(_owner_header_changes_v2==1,'Exact inherited pre-CUDA owner call must be retained with coordinator binding')
exec(compile(ast.fix_missing_locations(_owner_header_v2),__file__,'exec'),globals())

_preflight_v2=ast.parse(inspect.getsource(_capacity_owner_worker_v2.preflight));_preflight_path_changes_v2=0
for node in ast.walk(_preflight_v2):
    if isinstance(node,ast.Constant) and node.value=='orchestration/launch_V6_nonzero_short_combined_capacity_parent_v1.py':
        node.value='orchestration/launch_V6_nonzero_short_combined_capacity_parent_v2.py';_preflight_path_changes_v2+=1
require(_preflight_path_changes_v2==1,'Only exact additive coordinator filename changes preflight')
exec(compile(ast.fix_missing_locations(_preflight_v2),__file__,'exec'),globals())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
