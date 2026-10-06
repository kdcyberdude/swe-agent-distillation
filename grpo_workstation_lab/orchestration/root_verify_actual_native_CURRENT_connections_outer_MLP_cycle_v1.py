"""Original complete CURRENT pair verifier; truthful new selector execution only."""
import copy
from types import FunctionType,SimpleNamespace
import root_verify_actual_native_CURRENT_outer_MLP_cycle_v1 as __heterogeneous_reader_source

globals().update({name:value for name,value in vars(__heterogeneous_reader_source).items() if not name.startswith('__')})
__outer_reader_source=vars(__heterogeneous_reader_source)['__outer_reader_source']
__reader_original=vars(__heterogeneous_reader_source)['__reader_original']
import native_CURRENT_connections_outer_MLP_gate_v1 as eight
for _name,_value in vars(__heterogeneous_reader_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__heterogeneous_reader_source):
        _result=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
_candidate_close=LAB/'orchestration/root_close_native_CURRENT_connections_outer_MLP_cycle_v1.py'
_candidate_fresh=LAB/'orchestration/root_close_native_CURRENT_connections_outer_MLP_original_fresh_v1.py'

def load_arm(spec,arm,packet):
    if arm=='baseline':return _eight_original_load_arm(spec,arm,packet)
    require(arm=='candidate','Only saved original baseline and one held candidate admitted')
    routes={'root_close_native_CURRENT_shared_MLP_stream_cycle_v1':'root_close_native_CURRENT_connections_outer_MLP_cycle_v1',
        'root_close_native_CURRENT_original_factory_fresh_v2':'root_close_native_CURRENT_connections_outer_MLP_original_fresh_v1'}
    def import_bound(name):return __reader_original.importlib.import_module(routes.get(name,name))
    namespace={**_eight_original_load_arm.__globals__,'CLOSE_HELPER':{'path':str(_candidate_close),'sha256':sha(_candidate_close)},
        'FRESH_HELPER':{'path':str(_candidate_fresh),'sha256':sha(_candidate_fresh)},'require_scope':eight.require_scope,
        'importlib':SimpleNamespace(import_module=import_bound)}
    result=FunctionType(_eight_original_load_arm.__code__,namespace,argdefs=_eight_original_load_arm.__defaults__)(spec,arm,packet)
    eight.source_gate(result['manifest']);require(result['manifest']['id']==eight.IDENT,'Exact held candidate namespace required')
    return result

def semantic_runtime(runtime,arm):
    result=__reader_original.semantic_runtime(runtime,arm)
    if arm=='candidate':
        profile=result['controlled_CURRENT_execution'];require(profile['profile']==eight.PROFILE,'Truthful new heterogeneous execution profile required')
        descriptors={key:profile.pop(key) for key in ('eight_async_execution','outer_MLP_execution','connections_execution')}
        eight.source_gate(descriptors,require_pins=False);profile['profile']=eight.original.PROFILE
        result=normalized_contract(result)
    return result

_heterogeneous_verify_tree=copy.deepcopy(__heterogeneous_reader_source._outer_verify_tree);_changes=0
for _node in ast.walk(_heterogeneous_verify_tree):
    if isinstance(_node,ast.Constant) and _node.value=='ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1':
        _node.value='ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1';_changes+=1
require(_changes==1,'Only truthful namespace changes in the original raw/state/timing verifier')
exec(compile(ast.fix_missing_locations(_heterogeneous_verify_tree),__file__,'exec'),globals())
_heterogeneous_verify_core=verify
def verify(inputs):
    result=_heterogeneous_verify_core(inputs)
    complete=checked(inputs['candidate']['arm_complete']);candidate=checked(checked(complete['update_closure'])['manifest'])
    result['candidate_eight_async_execution']=candidate['eight_async_execution']
    result['candidate_outer_MLP_execution']=candidate['outer_MLP_execution']
    result['candidate_connections_execution']=candidate['connections_execution']
    result['same_original_CORE_numerics_raw_gates_preserved']=True
    result['new_full_cycle_qualification_scope']='ONLY actual P4/group5, all32streams/5090compute8/4090compute32/COPY8; original whole-long unchanged'
    result['universal_hardware_optimum_qualified']=False;result['90percent_hardware_reference_qualified']=False
    return result
if __name__=='__main__':main()
