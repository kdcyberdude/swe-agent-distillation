"""Fake-clock inspection/drain and exact source inverse; zero service calls."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType,SimpleNamespace

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    import grpo31_genuine_supervisor_v5_resume_20261008 as current
    import grpo31_genuine_supervisor_v4_resume_20261008 as prior
    import grpo31_genuine_readout_v4_resume_20261008 as reader
    import grpo31_genuine_readout_v3_resume_20261008 as old_reader
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    tree=copy.deepcopy(current._tree);reverse={v:k for k,v in current.REPLACEMENTS.items()}
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value in reverse:node.value=reverse[node.value]
    old=next(n for n in prior._tree.body if isinstance(n,ast.FunctionDef) and n.name=='no_signal_drain')
    for index,node in enumerate(tree.body):
        if isinstance(node,ast.FunctionDef) and node.name=='no_signal_drain':tree.body[index]=copy.deepcopy(old)
    check('inverse_supervisor_all_other_AST_identical',ast.dump(tree,include_attributes=False)==ast.dump(prior._tree,include_attributes=False))
    tree=copy.deepcopy(reader._tree);reverse={v:k for k,v in reader.REPLACEMENTS.items()}
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in reverse:node.value=reverse[node.value]
    check('inverse_reader_only_routing_AST_identical',ast.dump(tree,include_attributes=False)==ast.dump(old_reader._tree,include_attributes=False))
    check('all_row_and_native_density_helpers_same_code',reader.numeric_episode_gate is old_reader.numeric_episode_gate
        and reader.service_affinity_gate is old_reader.service_affinity_gate and reader.episode_affinity_gate is old_reader.episode_affinity_gate)
    terminal=dict(ActiveState='inactive',MainPID='0',ControlGroup='')
    def scenario(rows,groups=None,error_forever=None,deadline=1.):
        clock=[0.];seen=[];signals=[]
        class Ops:
            def run(self,command,*,timeout):seen.append(('run',timeout));return None
            def show(self,unit):
                seen.append(('show',unit));item=error_forever or rows.pop(0) if rows else error_forever or dict(ActiveState='active',MainPID='12',ControlGroup='')
                if isinstance(item,BaseException):raise item
                if item=='timeout':
                    self.run([],timeout=8);clock[0]+=seen[-1][1];raise subprocess.TimeoutExpired('systemctl',seen[-1][1])
                return item
            def cgroup_pids(self,group):
                seen.append(('cgroup',group));item=groups.pop(0) if groups else {12}
                if isinstance(item,Exception):raise item
                return item
            def terminate_exact_pid(self,*args):signals.append(args);raise AssertionError('No unverified signals allowed')
        fake_time=SimpleNamespace(monotonic=lambda:clock[0],sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        ns=dict(current.__dict__,time=fake_time);drain=FunctionType(current.inspection_safe_drain.__code__,ns)
        result=drain(SimpleNamespace(Ops=Ops),dict(unit='owned-original.service'),deadline)
        return result,clock[0],seen,signals
    result,now,seen,signals=scenario([RuntimeError('systemctl returncode1'),terminal])
    check('show_error_retried_then_terminal',result['terminal_observed'] and result['inspection_error_count']==1 and now<1)
    row=dict(ActiveState='inactive',MainPID='0',ControlGroup='/owned')
    result,now,seen,signals=scenario([row,row],groups=[OSError('cgroup read race'),set()])
    check('cgroup_error_retried_then_terminal',result['terminal_observed'] and result['inspection_error_count']==1)
    result,now,seen,signals=scenario([],error_forever=RuntimeError('unknown unit identity'))
    check('unknown_identity_retains_wait_until_deadline',not result['terminal_observed'] and now==1 and result['inspection_error_count']>0)
    result,now,seen,signals=scenario(['timeout'])
    check('show_timeout_bounded_to_remaining_original_deadline',not result['terminal_observed'] and now==1 and ('run',1.) in seen)
    result,now,seen,signals=scenario([terminal])
    check('valid_terminal_succeeds_immediately',result['terminal_observed'] and now==0)
    for name,row in [('active_blank_group',dict(ActiveState='active',MainPID='0',ControlGroup='')),
        ('missing_state',dict(MainPID='0',ControlGroup='')),('missing_PID',dict(ActiveState='inactive',ControlGroup='')),
        ('missing_ControlGroup',dict(ActiveState='inactive',MainPID='0')),
        ('failed_group_still_has_PID',dict(ActiveState='failed',MainPID='0',ControlGroup='/owned'))]:
        result,now,seen,signals=scenario([row]*6,groups=[{55}]*6)
        check(name+'_does_not_certify_terminal',not result['terminal_observed'] and now==1)
        check(name+'_never_signals_foreign_epoch',signals==[] and result['no_unverified_signal'])
    try:scenario([RuntimeError('Controller interrupted: 15')])
    except RuntimeError:check('controller_signal_not_swallowed',True)
    else:raise AssertionError('controller signal swallowed')
    try:scenario([KeyboardInterrupt()])
    except KeyboardInterrupt:check('hard_BaseException_not_swallowed',True)
    else:raise AssertionError('hard exception swallowed')
    check('same_original_lifetime_constants',current.GLOBAL_DEADLINE==prior.GLOBAL_DEADLINE==3500
        and current.SERVICE_LIFETIME==prior.SERVICE_LIFETIME==3300 and current.HARD_STOP==prior.HARD_STOP==30)
    result,now,seen,signals=scenario([],error_forever=RuntimeError('inspection unavailable'),deadline=10.)
    check('inspection_error_log_bounded_and_count_retained',len(result['inspection_errors'])==32 and result['inspection_error_count']>32
        and result['inspection_errors_truncated'] and now==10.)
    check('no_frameworks_or_services',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton')))
    report=dict(schema='grpo31_genuine_inspection_safe_drain_CPU_proof_v1',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),
        check_count=len(checks),checks=checks,source_sha256={str(Path(m.__file__)):sha(m.__file__) for m in (current,reader)},
        proof_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        reused_numeric_proof=dict(path=str(HERE/'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json'),sha256=sha(HERE/'grpo31-genuine-episode-resume-20261008-numeric-cpu-proof-v1.json')),
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,actual_future_episode_payload_reads=0,
        scope='Inspection errors cannot release queue locks by escaping fallback drain. The exact original deadlines and no-unverified-signal rule remain. Foreign/live/unknown states are never terminal admission; all failed phases remain failed.')
    with (HERE/'grpo31-genuine-episode-resume-20261008-drain-cpu-proof-v1.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),wall_seconds=report['wall_seconds'],peak_RSS_bytes=report['peak_RSS_bytes'])))


if __name__=='__main__':main()
