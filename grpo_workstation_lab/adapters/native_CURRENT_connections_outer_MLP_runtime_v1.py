"""One admitted selector binding; original outer-MLP/CORE/backward gates retained."""
import ast
import copy
from types import FunctionType
import native_CURRENT_outer_MLP_runtime_v1 as __runtime_source

globals().update({name:value for name,value in vars(__runtime_source).items() if not name.startswith('__')})
import native_CURRENT_connections_outer_MLP_gate_v1 as gate
PROFILE=gate.PROFILE
DELTA={**__runtime_source.DELTA,**gate.EXECUTION_FIELDS}
for _name,_value in vars(__runtime_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__runtime_source):globals()[_name]=bound(_value,globals())
_methods={name:bound(value,globals()) if isinstance(value,FunctionType) else value
    for name,value in vars(__runtime_source.CurrentRuntime).items() if name not in ('__dict__','__weakref__')}
_heterogeneous_backward_tree=copy.deepcopy(__runtime_source._backward_tree)
_changes={'import':0,'arguments':0}
for _node in ast.walk(_heterogeneous_backward_tree):
    if isinstance(_node,ast.Import):
        for _alias in _node.names:
            if _alias.name=='BASE_shared_host_MLP_eight_stream_attention_caller_v1':
                _alias.name='native_CURRENT_connections_outer_MLP_attention_v1';_changes['import']+=1
    elif isinstance(_node,ast.Call) and ast.unparse(_node.func)=='streams.attention_scope':
        _node.keywords.append(ast.keyword(arg=None,value=ast.parse('self.attention_admission(device)',mode='eval').body));_changes['arguments']+=1
require(_changes=={'import':1,'arguments':1},'Only original attention-scope backend and admitted arguments may change')
_heterogeneous_before_tree=copy.deepcopy(__runtime_source._before_tree);_changes={'field':0,'identity':0}
for _node in ast.walk(_heterogeneous_before_tree):
    if isinstance(_node,ast.Constant) and _node.value=='actual_eight_stream_scope':
        _node.value='actual_connections_stream_scope';_changes['field']+=1
    elif isinstance(_node,ast.Dict) and any(isinstance(key,ast.Constant) and key.value=='scope_closed_before_inspection' for key in _node.keys):
        _node.keys.append(ast.Constant('actual_connections_GPU_identity'))
        _node.values.append(ast.parse('self.heterogeneous_identity',mode='eval').body);_changes['identity']+=1
require(_changes=={'field':1,'identity':1},'Only actual selector identity/evidence may be appended')
_heterogeneous_close_tree=__runtime_source.method_tree('close_backward');_changes=0
for _node in ast.walk(_heterogeneous_close_tree):
    if isinstance(_node,ast.Import):
        for _alias in _node.names:
            if _alias.name=='BASE_shared_host_MLP_eight_stream_attention_caller_v1':
                _alias.name='native_CURRENT_connections_outer_MLP_attention_v1';_changes+=1
require(_changes==1,'Only selected attention closure module changes')
for _name,_tree in (('backward',_heterogeneous_backward_tree),('before_clip',_heterogeneous_before_tree),('close_backward',_heterogeneous_close_tree)):
    _scope=dict(globals());exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),_scope)
    _methods[_name]=bound(_scope[_name],globals())
CurrentRuntime=type('CurrentRuntime',(),_methods)
_heterogeneous_runtime_contract=CurrentRuntime.runtime_contract
_heterogeneous_parent_ready=parent_cpu_ready
_heterogeneous_close=CurrentRuntime.close_backward

def attention_admission(self,device):
    import qat_full_update as identities
    torch,dist=self.namespace['torch'],self.namespace['dist'];rank=dist.get_rank()
    require(rank in range(6) and torch.device(device).index==rank,'Original one-host rank device required')
    artifact=Path(self.manifest['resource_request']['artifact_root'])
    admission=json.loads((artifact/'parent_admission_v1.json').read_text())
    require(admission['manifest_sha256']==sha(self.args.runtime_manifest) and admission['source_sha256']==self.manifest['source_sha256']
        and admission['production_admission'] is admission['input_consumption'] is False,
        'Exact existing owned CURRENT admission bytes/source required before selector')
    actual=identities.verify_rank_device_identity(rank)
    self.heterogeneous_identity={'rank':rank,'physical_index':actual['physical_index'],'GPU_uuid':actual['gpu_uuid'],
        'pci_bus_id':actual['pci_bus_id'],'GPU_name':torch.cuda.get_device_properties(device).name,
        'manifest_sha256':admission['manifest_sha256']}
    lengths=[len(segment.input_ids) for rollout in self.namespace['_GROUP']['rollouts'] for segment in rollout.segments]
    require(lengths and all(0<length<=8767 for length in lengths),'Every actual GROUP segment must be short before selector construction')
    return {'maximum_sequence_length':max(lengths),'manifest':self.manifest,'admission':admission,
        'admitted_identity':self.heterogeneous_identity}

def runtime_contract(self,args):
    result=_heterogeneous_runtime_contract(self,args)
    result['controlled_CURRENT_execution']={**result['controlled_CURRENT_execution'],
        'connections_execution':self.manifest['connections_execution']}
    return result

def parent_cpu_ready(args,manifest,selected,earned_original_gate=None):
    result=_heterogeneous_parent_ready(args,manifest,selected,earned_original_gate)
    profile=result['runtime_contract']['controlled_CURRENT_execution']
    result['runtime_contract']['controlled_CURRENT_execution']={**profile,'connections_execution':manifest['connections_execution']}
    return result

def close_backward(self):
    _heterogeneous_close(self)
    gate.require_outer_scope(self.outer_mlp_state)

CurrentRuntime.attention_admission=attention_admission
CurrentRuntime.runtime_contract=runtime_contract
CurrentRuntime.close_backward=close_backward
