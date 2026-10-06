"""One additional whole-backward scope; original eight/async numerical core retained."""
import ast
from types import FunctionType
import native_CURRENT_eight_async_runtime_v1 as __runtime_source

globals().update({name:value for name,value in vars(__runtime_source).items() if not name.startswith('__')})
import native_CURRENT_outer_MLP_gate_v1 as gate
PROFILE=gate.PROFILE
DELTA={**__runtime_source.DELTA,**gate.EXECUTION_FIELDS}
for _name,_value in vars(__runtime_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__runtime_source): globals()[_name]=bound(_value,globals())
_methods={name:bound(value,globals()) if isinstance(value,FunctionType) else value
    for name,value in vars(__runtime_source.CurrentRuntime).items() if name not in ('__dict__','__weakref__')}
_backward_tree=__runtime_source.method_tree('backward')
_changes=0
for _node in ast.walk(_backward_tree):
    if hasattr(_node,'body') and isinstance(_node.body,list):
        for _index,_statement in reversed(list(enumerate(_node.body))):
            if isinstance(_statement,ast.Expr) and ast.unparse(_statement)== 'self.loop.enter_context(caller.backward_scope(self.storage, self.observer))':
                _node.body[_index+1:_index+1]=ast.parse("import qat_short_outer_checkpoint_MLP_v2 as outer_mlp\nself.outer_mlp_state = self.loop.enter_context(outer_mlp.short_outer_checkpoint_mlp_scope(policy, [len(segment.input_ids) for rollout in self.namespace['_GROUP']['rollouts'] for segment in rollout.segments], enabled=True))").body
                _changes+=1
require(_changes==1,'Only one original MLP-cache/initial-forward scope boundary may change')
_before_tree=__runtime_source.method_tree('before_clip'); _changes=0
for _node in ast.walk(_before_tree):
    if isinstance(_node,ast.Dict) and any(isinstance(key,ast.Constant) and key.value=='scope_closed_before_inspection' for key in _node.keys):
        _node.keys.append(ast.Constant('actual_outer_MLP_scope'))
        _node.values.append(ast.parse('self.outer_mlp_state',mode='eval').body);_changes+=1
require(_changes==1,'Only new scope evidence appended to original preclip row')
for _name,_tree in (('backward',_backward_tree),('before_clip',_before_tree)):
    _scope=dict(globals());exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),_scope)
    _methods[_name]=bound(_scope[_name],globals())
CurrentRuntime=type('CurrentRuntime',(),_methods)
_outer_runtime_contract=CurrentRuntime.runtime_contract
_outer_parent_ready=parent_cpu_ready
_outer_close=CurrentRuntime.close_backward


def runtime_contract(self,args):
    result=_outer_runtime_contract(self,args)
    result['controlled_CURRENT_execution']={**result['controlled_CURRENT_execution'],'outer_MLP_execution':self.manifest['outer_MLP_execution']}
    return result


def parent_cpu_ready(args,manifest,selected,earned_original_gate=None):
    result=_outer_parent_ready(args,manifest,selected,earned_original_gate)
    profile=result['runtime_contract']['controlled_CURRENT_execution']
    result['runtime_contract']['controlled_CURRENT_execution']={**profile,'outer_MLP_execution':manifest['outer_MLP_execution']}
    return result


def close_backward(self):
    _outer_close(self)
    gate.require_outer_scope(self.outer_mlp_state)


CurrentRuntime.runtime_contract=runtime_contract
CurrentRuntime.close_backward=close_backward
