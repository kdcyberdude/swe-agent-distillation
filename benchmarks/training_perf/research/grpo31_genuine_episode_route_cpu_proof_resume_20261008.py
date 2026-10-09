"""Bounded source/strict-binding tests; no service, Docker or episode execution."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import CodeType,FunctionType,ModuleType
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_genuine_episode_route_resume_20261008 as r


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def source_functions(filename,module,selected=None):
        path=r.ADAPTERS/filename
        source=path.read_text();tree=ast.parse(source)
        nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and (selected is None or node.name in selected)]
        code=compile(source,str(path),'exec')
        original={x.co_name:x for x in code.co_consts if isinstance(x,CodeType)}
        for node in nodes:
            defaults=tuple(ast.literal_eval(x) for x in node.args.defaults) or None
            function=FunctionType(original[node.name],module.__dict__,node.name,defaults)
            function.__kwdefaults__={arg.arg:ast.literal_eval(value) for arg,value in
                zip(node.args.kwonlyargs,node.args.kw_defaults) if value is not None} or None
            module.__dict__[node.name]=function
        return all(module.__dict__[node.name].__code__ is original[node.name] for node in nodes)
    # Compile exact source definitions only. Historical top-level imports can
    # load NumPy; neither those imports nor real episode functions execute here.
    common=ModuleType('fresh_grounded_K6_common_v1')
    common.__dict__.update(Path=Path,urlsplit=urlsplit,MODEL='gemma-4-31b-it-qat-w4a16-ct',LAB=r.ROOT/'grpo_workstation_lab')
    check('exact_compiled_original_common_binding_code',source_functions('fresh_grounded_K6_common_v1.py',common,{'require','validate_binding'}))
    geometry=ModuleType('single5090_native_policy_geometry_v1')
    geometry.__dict__.update(Path=Path,urlsplit=urlsplit,common=common)
    tree=ast.parse((r.ADAPTERS/'single5090_native_policy_geometry_v1.py').read_text())
    assignment=next(x for x in tree.body if isinstance(x,ast.Assign) and ast.unparse(x.targets[0])=='GEOMETRY')
    geometry.GEOMETRY=ast.literal_eval(assignment.value)
    check('exact_compiled_original_PP1_binding_code',source_functions('single5090_native_policy_geometry_v1.py',geometry,{'validate_binding'}))
    dispatch=ModuleType('native_current_policy_geometry_dispatch_v1')
    dispatch.__dict__.update(common.__dict__);dispatch.__dict__.update(pp3=common,pp1=geometry)
    check('exact_compiled_original_dispatch_code',source_functions('native_current_policy_geometry_dispatch_v1.py',dispatch))
    original=ModuleType('fresh_grounded_K6_group_entry_v1');original.c=common
    check('exact_compiled_all_original_group_entry_function_code',source_functions('fresh_grounded_K6_group_entry_v1.py',original))
    route=r.bind_original(original,dispatch)
    functions={n:f for n,f in route.original.__dict__.items() if isinstance(f,FunctionType)
        and f.__globals__ is route.original.__dict__}
    check('all_original_function_code_objects_defaults_closures_preserved',all(
        route.namespace[n].__code__ is f.__code__ and route.namespace[n].__defaults__==f.__defaults__
        and route.namespace[n].__closure__ is f.__closure__ and route.namespace[n].__kwdefaults__==f.__kwdefaults__
        for n,f in functions.items()))
    check('private_function_globals_and_strict_dispatcher',all(route.namespace[n].__globals__ is route.namespace
        for n in functions) and route.namespace['c'] is route.common)
    check('original_common_namespace_and_functions_unmodified',route.original.c.__name__=='fresh_grounded_K6_common_v1'
        and all(route.original.__dict__[n] is f and f.__globals__ is route.original.__dict__ for n,f in functions.items()))
    check('run_attempt_validate_episode_and_action_constructor_same_original_code',all(
        route.namespace[n].__code__ is functions[n].__code__ for n in ['run_attempt','validate_episode','agent_case','digest']))
    def service(name):
        artifact=r.ROOT/'grpo_workstation_lab/experiments'/('CPUROUTESYNTHETIC'+name.upper())
        return {'artifact_root':str(artifact),'owner_path':str(artifact/'parent_owned_v1.json'),
            'base_url':'http://127.0.0.1:'+('8055' if name=='acting' else '8056')+'/v1',
            'unit':'grpo-lab-cpuroute-'+name+'.service'}
    binding={'schema_version':2,'root_authorized_once':True,'native_policy_geometry':copy.deepcopy(geometry.GEOMETRY),
        'acting':service('acting'),'summary':service('summary'),
        'policy':{'version':'base','alias':route.common.MODEL,'checkpoint':'original-base-model-source'}}
    binding['acting'].update(native_capture_required=True,workers=[{'pp_rank':0,'pid':12345}])
    check('complete_schema2_BASE_binding_validated_by_original_PP1_validator',route.common.validate_binding(binding) is binding)
    for name,change in [('ACTOR_only_not_real_binding',lambda x:x.pop('summary')),
        ('not_root_authorized',lambda x:x.update(root_authorized_once=False)),
        ('TP6_geometry',lambda x:x['native_policy_geometry'].update(tensor_parallel_size=6)),
        ('wrong_worker_rank',lambda x:x['acting']['workers'][0].update(pp_rank=2)),
        ('schema1_with_PP1_override',lambda x:x.update(schema_version=1)),
        ('unknown_schema',lambda x:x.update(schema_version=9))]:
        candidate=copy.deepcopy(binding);change(candidate)
        try:route.common.validate_binding(candidate)
        except (ValueError,KeyError):check(name+'_rejected',True)
        else:raise AssertionError(name)
    check('no_framework_imports',not any(n in sys.modules for n in ['torch','vllm','transformers','numpy','triton']))
    value={'schema':'grpo31_genuine_episode_route_CPU_proof_v1','status':'PASS','checks':len(checks),'passed_checks':checks,
        'original_function_names':sorted(functions),'wall_seconds':time.monotonic()-began,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_calls':0,'framework_imports':0,'service_launches':0,'Docker_calls':0,'episode_attempts':0,
        'actual_actor_outcome_reads':0,'synthetic_bindings_are_live_evidence':False,
        'coverage_limit':'Same pure namespace binder against exact source-compiled original module/function code objects and original static binding guards. Original historical module import graph (loads NumPy), live services, raw episodes, grader and density were not executed. Runtime supervisor still requires root preparation/admission.'}
    with Path(output).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps({'checks':len(checks),'wall_seconds':value['wall_seconds'],'peak_RSS_bytes':value['peak_RSS_bytes']}))


if __name__=='__main__':main(sys.argv[1])
