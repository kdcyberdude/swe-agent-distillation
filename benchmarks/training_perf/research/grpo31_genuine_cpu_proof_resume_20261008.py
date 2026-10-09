"""Small stdlib source/namespace/lifetime proof; no live actor or episode evidence."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import CodeType,FunctionType,ModuleType,SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_genuine_authority_resume_20261008 as a
import grpo31_genuine_service_resume_20261008 as s
import grpo31_genuine_capture_resume_20261008 as capture
import grpo31_genuine_episode_entry_resume_20261008 as episode
import grpo31_genuine_supervisor_resume_20261008 as supervisor


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def dump(tree):return ast.dump(tree,include_attributes=False)
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,AssertionError):checks.append(name);return
        raise AssertionError(name)
    # Invert only the declared AST namespace/resource changes; every other
    # original statement, including verify_call/full_prefill_gate, is identical.
    inverse=copy.deepcopy(a._tree)
    replacements={
        'single5090_current31b_genuine_base_actor_resume_20261008':'single5090_current31b_gpu5_prefill_actor_resume_20261008',
        'grpo31_genuine_BASE_dual_scope_resume_20261008':'grpo31_gpu5_prefill_actor_resume_20261008',
        'grpo31-genuine-episode-resume-20261008-source-packet-v1.json':'grpo31-actor-gpu5-prefill-resume-20261008-source-packet-v1.json',
        'grpo31_genuine_BASE_source_packet_v1':'grpo31_gpu5_prefill_actor_source_packet_v1'}
    for node in ast.walk(inverse):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in replacements:node.value=replacements[node.value]
        if isinstance(node,ast.IfExp) and ast.unparse(node)=="3300 if role == 'actor' else 3300":node.body.value=840;node.orelse.value=900
        if isinstance(node,ast.Subscript) and ast.unparse(node)=="packet['genuine_BASE_source_only']":node.slice.value='diagnostic_only'
    check('authority_inverse_AST_exact_frozen_prefill_source',dump(inverse)==dump(a.prior._tree))
    check('authority_six_exact_namespace_lifetime_scope_seams',len(a.SEAMS)==6 and set(a.SEAMS.values())=={1})
    inverse=copy.deepcopy(s._tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='grpo31_genuine_authority_resume_20261008':node.names[0].name='grpo31_actor_gpu5_prefill_core_resume_20261008'
        if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_site_resume_20261008':node.value='grpo31_actor_gpu5_prefill_site_resume_20261008'
        if isinstance(node,ast.IfExp) and ast.unparse(node)=="3300 if role == 'actor' else 3300":node.body.value=840;node.orelse.value=900
        if isinstance(node,ast.keyword) and node.arg=='timeout_stop_seconds':node.value.value=20
    check('service_inverse_AST_exact_frozen_PPID_request_worker',dump(inverse)==dump(s.prior._tree))
    check('service_four_exact_core_site_lifetime_stop_seams',s.SEAMS==dict(core=1,site=1,lifetime=1,stop=1))
    fake_d=SimpleNamespace(PLAN=Path('/synthetic/packet.json'),ROOT=Path('/synthetic'),
        read=lambda path:dict(source_sha256={'real-episode.py':'synthetic-digest'}),sha=lambda path:'packet-digest')
    build=FunctionType(s.build.__code__,dict(s.__dict__,d=fake_d,
        _build=lambda *args:dict(source_sha256={'original.py':'original-digest'})))
    built=build('actor','CPUONLY',8070,False)
    check('service_rebuild_includes_complete_packet_and_packet_pin',built['source_sha256']==
        {'original.py':'original-digest','real-episode.py':'synthetic-digest','packet.json':'packet-digest'})
    check('service_build_source_scope_never_fullcycle',built['genuine_episode_source_eligible'] is True and built['full_cycle_admission'] is False)
    for name in ('full_prefill_gate','model_metadata_gate','actor_startup_tree','install_numeric','verify_call'):
        original=next(n for n in a.prior._tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        actual=next(n for n in a._tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        check('unchanged_native_math_or_gate_AST_'+name,dump(actual)==dump(original))
    for role in ('actor','compactor'):
        check('unchanged_actual_recipe_'+role,a.recipe(role,'CPUONLY',8070)==a.prior.recipe(role,'CPUONLY',8070))
    geometry=ast.parse((a.ADAPTERS/'single5090_native_policy_geometry_v1.py').read_text())
    validator=next(n for n in geometry.body if isinstance(n,ast.FunctionDef) and n.name=='validate_binding')
    check('original_full_geometry_scope_is_acting_AND_summary',any(isinstance(n,ast.Tuple) and ast.literal_eval(n)==('acting','summary')
        for n in ast.walk(validator) if isinstance(n,ast.Tuple) and all(isinstance(x,ast.Constant) for x in n.elts)))
    authority_tree=ast.parse(Path(a.__file__).read_text())
    binding=next(n for n in authority_tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_binding')
    check('genuine_authority_calls_full_original_geometry_validator',any(isinstance(n,ast.Call) and ast.unparse(n.func)=='geometry.validate_binding' for n in ast.walk(binding)))
    check('genuine_authority_checks_BOTH_source_and_resident_ranges',"('acting', 'actor', [5], [0])" in ast.unparse(binding)
        and "('summary', 'compactor', [2, 3, 4], [0, 1, 2])" in ast.unparse(binding))
    # Compile function code objects without executing original heavy imports.
    source=episode.GROUP.read_text();compiled=compile(source,str(episode.GROUP),'exec')
    original=ModuleType('synthetic_original_group');original.c=object()
    for code in compiled.co_consts:
        if isinstance(code,CodeType):original.__dict__[code.co_name]=FunctionType(code,original.__dict__)
    common=object();bound=episode.group_namespace(original,common)
    functions={name:value for name,value in original.__dict__.items() if isinstance(value,FunctionType)}
    check('all_group_function_code_defaults_closures_unchanged',all(bound[name].__code__ is value.__code__
        and bound[name].__defaults__==value.__defaults__ and bound[name].__closure__ is value.__closure__ for name,value in functions.items()))
    check('group_private_namespace_only_c_replaced',bound['c'] is common and original.c is not common
        and all(bound[name].__globals__ is bound and value.__globals__ is original.__dict__ for name,value in functions.items()))
    check('original_run_attempt_validate_episode_and_grader_routing_unchanged',all(name in functions for name in ('run_attempt','validate_episode','agent_case')))
    runner=ModuleType('synthetic_original_runner')
    exec(compile('def main(): return common\ndef install_capture(value): return common,value','synthetic','exec'),runner.__dict__)
    runner.common=object();routed=capture.bind_runner(runner,common)
    check('capture_namespace_preserves_code_and_original_module',routed['main'].__code__ is runner.main.__code__
        and routed['install_capture'].__code__ is runner.install_capture.__code__ and routed['main']() is common and runner.main() is runner.common)
    fakecommon=SimpleNamespace(require=a.require,validate_binding=lambda b:b,train_task=lambda task:(5,True),MODEL=a.MODEL.name,MODEL_SHA256=a.BASE_SHA)
    fakeparent=SimpleNamespace(request=lambda out,**kw:dict(artifact_root=str(out),**kw))
    b={'acting':{'base_url':'http://127.0.0.1:8070/v1','artifact_root':str(a.LAB/'experiments/CPUONLY'), 'unit':'grpo-lab-cpuonly.service'},
        'policy':dict(version='base',alias=a.MODEL.name,checkpoint='original')}
    args=SimpleNamespace(id='CPUONLY',task='fastapi_14301',seed_base=2026092900,iteration=1,parallel_attempts=1,episode_seconds=1800,model_receipt=None)
    manifest=episode.build_original(args,b,fakecommon,fakeparent)
    check('all_six_original_seeds_and_pending_rows',len(manifest['episodes'])==6 and [r['seed'] for r in manifest['episodes']]==list(range(2026092900,2026092906)))
    check('original_1800s_retry0_memory8192_context32768_margin256',all(manifest[k]==v for k,v in
        dict(episode_timeout_seconds=1800,retry_count=0,rendered_memory_max_tokens=8192,combined_context_tokens=32768,safety_margin=256).items()))
    for option,value in (('--max-steps','60'),('--context','32768'),('--max-output-tokens','2048'),('--tool-timeout-seconds','60'),('--compaction-threshold','24576')):
        check('original_episode_argv_'+option,all(r['argv'][r['argv'].index(option)+1]==value for r in manifest['episodes']))
    check('new_runner_only_source_routing_seam',all(r['argv'][1]==str(episode.CAPTURE) for r in manifest['episodes']))
    check('prelaunch100s_fits_two15s_clients_plus3300_and30_before3500',supervisor.lifetime_gate(0,100) is None and 100+30+3330==3460)
    reject('late_prelaunch100p001_rejected_before_launch',lambda:supervisor.lifetime_gate(0,100.001))
    launches=dict(acting=100,summary=115)
    value=supervisor.lifetime_gate(0,900,launches)
    check('both_actual_launch_relative_attempt_and_Docker_closure_gate',value['attempt_deadline_monotonic']==2940
        and value['original_episode_seconds']==1800 and value['Docker_cleanup_seconds']==120)
    reject('missing_summary_lifetime_rejected',lambda:supervisor.lifetime_gate(0,900,dict(acting=100)))
    reject('insufficient_either_service_lifetime_rejected',lambda:supervisor.lifetime_gate(0,1100,dict(acting=0,summary=115)))
    reject('controller_envelope_overrun_rejected',lambda:supervisor.lifetime_gate(0,1200,dict(acting=1000,summary=1000)))
    # A tiny fake clock proves fallback observes terminal or holds to its
    # bounded deadline. It cannot signal an unverified process.
    class Clock:
        def __init__(self):self.value=0
        def monotonic(self):return self.value
        def sleep(self,duration):self.value+=duration
    for closed in (True,False):
        clock=Clock();ops=SimpleNamespace(show=lambda unit:dict(ActiveState='inactive' if closed else 'active',MainPID='0' if closed else '123',ControlGroup='/synthetic'),
            cgroup_pids=lambda group:[] if closed else [123])
        p=SimpleNamespace(Ops=lambda:ops)
        function=FunctionType(supervisor.no_signal_drain.__code__,dict(supervisor.__dict__,time=clock))
        result=function(p,dict(unit='synthetic'),.6)
        check('fallback_terminal_observation_'+str(closed),result['terminal_observed'] is closed and result['no_unverified_signal'] is True
            and result['queue_leases_retained_through_wait'] is True and (closed or clock.value>=.6))
    check('no_framework_imports_or_GPU_services',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')))
    value=dict(schema='grpo31_genuine_source_CPU_proof_v1',status='PASS',checks=len(checks),passed_checks=checks,
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=sorted(os.sched_getaffinity(0)),GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,
        actual_future_episode_or_density_reads=0,episode_attempts=0,
        coverage_limit='Exact inverse source/recipe/namespace code-object proofs plus synthetic launch-relative lifetime and no-signal fallback checks. Actual module import graph, systemd/HTTP/Docker/owner/native all-action checks and genuine episode are not executed or qualified.')
    with Path(output).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps({key:value[key] for key in ('checks','wall_seconds','peak_RSS_bytes')}))


if __name__=='__main__':main(sys.argv[1])
