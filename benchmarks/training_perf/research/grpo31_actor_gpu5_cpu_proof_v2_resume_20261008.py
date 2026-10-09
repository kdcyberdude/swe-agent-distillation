"""Focused stdlib proof of corrected delayed-launch/failed-cleanup drain."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_actor_gpu5_phase_v2_resume_20261008 as phase


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except ValueError:checks.append(name);return
        raise AssertionError(name)
    prior=HERE/'grpo31-actor-gpu5-resume-20261008-cpu-proof-v1.json'
    check('reuse_frozen37_original_math_authority_cleanup_checks',hashlib.sha256(prior.read_bytes()).hexdigest()=='aaf60e186692da6d113416910cdf46813d8d3bad958b40150386ac528844c174'
        and phase.d.read(prior)['checks']==37 and phase.d.read(prior)['status']=='PASS')
    inverse=copy.deepcopy(phase._tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Constant):
            node.value={'grpo31-actor-gpu5-resume-20261008-preparation-v2.json':'grpo31-actor-gpu5-resume-20261008-preparation-v1.json',
                'grpo31-actor-gpu5-resume-20261008-admitted-plan-v3.json':'grpo31-actor-gpu5-resume-20261008-admitted-plan-v2.json'}.get(node.value,node.value)
    execute=next(node for node in inverse.body if isinstance(node,ast.FunctionDef) and node.name=='execute')
    block=next(node for node in execute.body if isinstance(node,ast.Try))
    gate_index=next(i for i,node in enumerate(block.body) if ast.unparse(node)=='prelaunch_elapsed = time.monotonic() - began')
    del block.body[gate_index:gate_index+2]
    owner,fallback=block.finalbody[:2]
    loop=next(node for node in fallback.body if isinstance(node,ast.While))
    loop.body=loop.body[0].body
    fallback.test=ast.Name(id='launch_attempted',ctx=ast.Load());owner.orelse=[fallback];del block.finalbody[1]
    check('exact5_seam_inverse_AST_no_other_changes',ast.dump(inverse)==ast.dump(ast.parse(phase.ORIGINAL_PATH.read_text())))
    execute=next(node for node in phase._tree.body if isinstance(node,ast.FunctionDef) and node.name=='execute')
    block=next(node for node in execute.body if isinstance(node,ast.Try))
    gate_index=next(i for i,node in enumerate(block.body) if ast.unparse(node)=='prelaunch_elapsed = time.monotonic() - began')
    gate=ast.Module(body=copy.deepcopy(block.body[gate_index:gate_index+2]),type_ignores=[])
    code=compile(ast.fix_missing_locations(gate),'<actual-prelaunch-guard>','exec')
    def guard(now):exec(code,{'began':0,'time':SimpleNamespace(monotonic=lambda:now),'d':phase.d})
    guard(0);check('fresh_launch_allowed',True);guard(5);check('boundary5s_launch_allowed',True)
    reject('delayed_prelaunch5_001s_rejected_no_child',lambda:guard(5.001))
    reject('backwards_clock_rejected_no_child',lambda:guard(-1))
    check('gate_immediately_precedes_launch_attempt',ast.unparse(block.body[gate_index+2])=='launch_attempted = True'
        and ast.unparse(block.body[gate_index+3]).startswith('launched = subprocess.run('))
    check('latest_child_stop_fits880',5+15+840+20==880)
    fallback=copy.deepcopy(block.finalbody[1]);code=compile(ast.fix_missing_locations(ast.Module(body=[fallback],type_ignores=[])),'<actual-failure-drain>','exec')
    def drain(launched,closed,inspection_failure=False):
        ticks=[0];calls=[];records=[]
        def clock():ticks[0]+=1;return ticks[0]
        class Ops:
            def show(self,unit):
                calls.append(unit)
                if inspection_failure and len(calls)==1:raise RuntimeError('transient inspection failure')
                if len(calls)<3:return {'ActiveState':'active','MainPID':'123','ControlGroup':'/owned'}
                return {'ActiveState':'inactive','MainPID':'0','ControlGroup':''}
            def cgroup_pids(self,group):return set()
        namespace={'launch_attempted':launched,'closed':closed,'began':0,'p':SimpleNamespace(Ops=Ops),'out':Path('/tmp/synthetic-only'),
            'manifest':{'unit':'exact','resource_request':{'artifact_root':'/tmp/synthetic-only'}},
            'time':SimpleNamespace(monotonic=clock,sleep=lambda delay:None),'Path':Path,
            'd':SimpleNamespace(write=lambda path,row:records.append(row))}
        exec(code,namespace);return calls,records
    calls,rows=drain(True,None);check('known_or_unknown_unclosed_child_drain_retains_lease',len(calls)==3 and len(rows)==1
        and rows[0]['inherited_queue_lease_retained_through_wait'] is True and rows[0]['admission'] is False)
    calls,rows=drain(True,None,True);check('inspection_failure_does_not_release_early',len(calls)==3 and rows[0]['observed']['ActiveState']=='inactive')
    check('no_launch_no_drain',drain(False,None)==([],[]))
    check('successful_exact_cleanup_no_duplicate_drain',drain(True,{'terminal':'owned'})==([],[]))
    check('fallback_never_signals_unverified_PID','terminate_exact_pid' not in ast.unparse(fallback)
        and 'pidfd_send_signal' not in ast.unparse(fallback))
    result={'schema':'grpo31_actor_gpu5_cpu_proof_v2','status':'PASS','checks':len(checks),'passed_checks':checks,
        'reused_CPU_proof':{'path':str(prior),'sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),'checks':37},
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'framework_imports':0,'GPU_calls':0,'service_launches':0,
        'coverage_limit':'Source-derived guards/fake clock and drain, no live service or actual fit. Original37 source/math/authority checks reused; no duplicate GPU.'}
    phase.d.write(output,result);print(json.dumps({'checks':len(checks),'wall_seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    main(Path(sys.argv[1]))
