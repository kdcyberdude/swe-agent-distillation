"""Keep V1 scheduling; require truthful per-phase source peer status."""
import ast
import inspect
from types import FunctionType
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as _controller_source_v2

globals().update({name:value for name,value in vars(_controller_source_v2).items() if not name.startswith('__')})
for _name,_value in vars(_controller_source_v2).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(_controller_source_v2):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
_tree=ast.parse(inspect.getsource(_controller_source_v2.execute));_count=0
for _node in ast.walk(_tree):
    if isinstance(_node,ast.Compare) and ast.unparse(_node)=="review['status'] == 'pass'":
        _node.comparators[0]=ast.parse("'pass' if key == 'fresh_source_CPU_peer' else 'pass_CPU_source_scope_only'",mode='eval').body
        _count+=1
require(_count==1,'Exactly one explicit per-phase source-review status seam required')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())

if __name__=='__main__':main()
