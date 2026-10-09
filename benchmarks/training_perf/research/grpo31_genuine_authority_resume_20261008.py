"""Fresh BASE dual-service authority; original PP1 native-density gates retained."""
import ast
import copy
import hashlib
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import grpo31_actor_gpu5_prefill_core_resume_20261008 as prior

PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='28e6e8035e01723a0898d39276f449d5ac8a1d7cdb82620a3885f2ac8bcbfd03':
    raise ValueError('Frozen current full-prefill authority changed')


def authority_tree(tree):
    tree=copy.deepcopy(tree)
    replacements={
        'single5090_current31b_gpu5_prefill_actor_resume_20261008':'single5090_current31b_genuine_base_actor_resume_20261008',
        'grpo31_gpu5_prefill_actor_resume_20261008':'grpo31_genuine_BASE_dual_scope_resume_20261008',
        'grpo31-actor-gpu5-prefill-resume-20261008-source-packet-v1.json':'grpo31-genuine-episode-resume-20261008-source-packet-v1.json',
        'grpo31_gpu5_prefill_actor_source_packet_v1':'grpo31_genuine_BASE_source_packet_v1',
    }
    counts={value:0 for value in replacements};counts.update(lifetime=0,scope=0)
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in replacements:
            counts[node.value]+=1;node.value=replacements[node.value]
        if isinstance(node,ast.IfExp) and ast.unparse(node)=="840 if role == 'actor' else 900":
            node.body.value=3300;node.orelse.value=3300;counts['lifetime']+=1
        if isinstance(node,ast.Subscript) and ast.unparse(node)=="packet['diagnostic_only']":
            node.slice.value='genuine_BASE_source_only';counts['scope']+=1
    if any(count!=1 for count in counts.values()):raise ValueError('Exact genuine authority seams differ: '+str(counts))
    return ast.fix_missing_locations(tree),counts


_tree,SEAMS=authority_tree(prior._tree)
exec(compile(_tree,str(PRIOR),'exec'),globals())
_preflight=preflight
_verify_call=verify_call


def preflight(path,role=None,runtime=False):
    value=_preflight(path,role,runtime)
    require(value['resource_request']['timeout_stop_seconds']==30
        and value['genuine_episode_source_eligible'] is True
        and value['full_cycle_admission'] is False,
        'Fresh genuine source scope and hard-stop envelope required')
    return value


def validate_binding(binding,live=False):
    """Keep the original ACTING+SUMMARY validator and check both actual services."""
    sys.path[:0]=[str(ADAPTERS),str(LAB/'orchestration')]
    import single5090_native_policy_geometry_v1 as geometry
    import fresh_grounded_K6_common_v1 as common
    geometry.validate_binding(binding)
    require(binding['policy']==dict(version='base',alias=MODEL.name,
        checkpoint='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
        and binding.get('scope')=='GENUINE_BASE_DUAL_SCOPE_ONE_ATTEMPT'
        and binding.get('original_episode_binding_eligible') is True,
        'Genuine unchanged BASE binding, no diagnostic handle reinterpretation')
    for name,role,indices,ranks in (('acting','actor',[5],[0]),('summary','compactor',[2,3,4],[0,1,2])):
        service=binding[name];path=Path(service['artifact_root'])/'manifest.json'
        manifest=preflight(path,role)
        require(manifest['resource_request']['physical_gpu_indices']==indices
            and sorted(worker['pp_rank'] for worker in service['workers'])==ranks
            and len({worker['pid'] for worker in service['workers']})==len(ranks)
            and service['unit']==manifest['unit']
            and service['original_service_owner']['unit']==manifest['unit']
            and service['server_config_sha256']==sha(path.parent/'server_config.json'),
            'Actual dual-service source/geometry/owner/config binding differs')
        require(read(service['owner_path'])==service['original_service_owner'], 'Archived original service owner differs')
        for worker in service['workers']:
            resident=read(worker['resident_path']);rank=worker['pp_rank']
            require(sha(worker['resident_path'])==worker['resident_sha256']
                and resident['pid']==worker['pid'] and resident['pp_rank']==rank
                and resident['invocation_id']==service['original_service_owner']['invocation_id']
                and resident['policy_version']=='base' and resident['loaded_lora_adapter_ids']==[]
                and resident['max_model_len']==32768,'Original zero-adapter resident epoch differs')
            if name=='acting':geometry.validate_resident(resident)
            else:require(resident['pp_layers']==[20*rank,20*(rank+1)]
                and resident['full_resident_weight_equivalence_verified'] is False,
                'Actual frozen PP3 resident range differs')
        if live:common.service_gate(binding,name)
    return binding


def verify_call(binding,case,http_spec,capacity_spec=None):
    validate_binding(binding)
    actor=Path(binding['acting']['artifact_root'])
    expected=actor/'capacity/result.json'
    spec=capacity_spec or dict(path=str(expected),sha256=sha(expected))
    require(Path(spec['path']).resolve()==expected,'Fresh same-epoch capacity required')
    return _verify_call(binding,case,http_spec,spec)


def native_join(binding,body,response):
    validate_binding(binding,live=True)
    import single5090_native_policy_verify_v1 as original
    return original.native_join(binding,body,response)


def common_namespace():
    """Original helpers/code objects with only explicit geometry authority routing."""
    sys.path[:0]=[str(ADAPTERS),str(LAB/'orchestration'),str(ROOT/'benchmarks')]
    import native_current_policy_geometry_dispatch_v1 as original
    namespace=dict(original.__dict__,validate_binding=lambda binding:validate_binding(binding,live=True),native_join=native_join,verify_call=verify_call)
    for name,value in original.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is original.__dict__ and name not in ('validate_binding','native_join','verify_call'):
            bound=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            bound.__kwdefaults__=value.__kwdefaults__;namespace[name]=bound
    return SimpleNamespace(**namespace)


if __name__=='__main__':
    print('{"status":"DEFAULT_OFF_SOURCE_AUTHORITY_ONLY","GPU_calls":0,"service_launches":0,"full_cycle_admission":false}')
