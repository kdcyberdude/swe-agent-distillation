"""Add only explicit frozen-builder admission metadata to sealed V1 parent."""
import ast
import copy
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v1 as previous

globals().update({name:value for name,value in vars(previous).items() if not name.startswith('__')})
for _name,_value in vars(previous).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(previous):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__; globals()[_name]=_bound

PARENT_PACKET=G/'reports/native_CURRENT_shared_MLP_stream_parent_v2_CPU_readiness.json'
_previous_build=build


def build(args):
    manifest,ready=_previous_build(args)
    if manifest is not None:
        manifest['input_consumption']=False
        manifest['source_sha256'].update(c.load(PARENT_PACKET)['source_sha256'])
    return manifest,ready


_execution=copy.deepcopy(previous._execute_tree)
_admission_changes=0
_preclip_changes=0
for _index,_node in enumerate(_execution.body[0].body):
    if isinstance(_node,ast.Expr) and ast.unparse(_node)=='artifact.mkdir(mode=448)':
        _execution.body[0].body[_index+1:_index+1]=ast.parse("(artifact / manifest['controlled_arm'] / 'preclip').mkdir(mode=0o700,parents=True)").body
        _preclip_changes+=1; break
c.require(_preclip_changes==1,'Exactly one prelaunch create-only preclip directory seam required')
for _node in ast.walk(_execution):
    if isinstance(_node,ast.Call) and ast.unparse(_node.func)=='p.create' and len(_node.args)==2 \
            and ast.unparse(_node.args[0])=="artifact / 'parent_admission_v1.json'":
        c.require(isinstance(_node.args[1],ast.Dict),'Original native admission dictionary required')
        _node.args[1].keys.extend([ast.Constant('production_admission'),ast.Constant('input_consumption'),ast.Constant('source_sha256')])
        _node.args[1].values.extend([ast.Constant(False),ast.Constant(False),ast.parse("manifest['source_sha256']",mode='eval').body])
        _admission_changes+=1
c.require(_admission_changes==1,'Exactly one explicit frozen-builder admission metadata seam required')
exec(compile(ast.fix_missing_locations(_execution),__file__,'exec'),globals())
_execute_v4=_current_execute

if __name__=='__main__': main()
