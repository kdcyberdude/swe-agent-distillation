"""Tiny source/CPU mocks only; never launch nsys, systemd, NVTX, CUDA or a model."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

SOURCE=Path(__file__).with_name('grpo31_v5_native_trace_runtime_admission_capability_resume_20261009_v3.py')
RESULT=Path(__file__).with_name('grpo31_v5_native_trace_runtime_admission_CPU_capability_supervisor_sourceproof_resume_20261009_result_v3.json')


def main():
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    assert sorted(os.sched_getaffinity(0))==[42]
    assert not RESULT.exists()
    began=time.monotonic()
    spec=importlib.util.spec_from_file_location('_supervisor_sourceproof_v3',SOURCE)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    checks=[]
    def checked(name, test):
        assert test, name
        checks.append(name)
    def rejects(call):
        try:
            call()
        except (ValueError,RuntimeError):
            return True
        return False
    checked('whole_frozen_v2_AST_inverse_and_exact_seams',m.SOURCE_SEAMS['whole_frozen_v2_AST_inverse'])
    default=subprocess.run([sys.executable,str(SOURCE)],capture_output=True,text=True,timeout=3)
    checked('default_off_zero_service_profiler_launches',default.returncode==0 and json.loads(default.stdout)==dict(status='DEFAULT_OFF',profiler_launches=0,service_launches=0))
    with tempfile.TemporaryDirectory(prefix='grpo31-CPU-v3-proof-') as directory:
        base=Path(directory)
        plan=dict(artifact_root=str(base),session_prefix='grpo31tracecpuoct09v300',admission_path=str(base/'not-authorized.json'))
        invocation='a'*32
        unit='grpo-lab-'+plan['session_prefix']+'-duration30.service'
        cgroup='/test/'+unit
        output=base/'duration30'
        output.mkdir()
        profile=m.BOUND['profile_argv']('duration30',output,plan)
        main_pid=os.getpid()
        class Ops:
            def __init__(self):
                self.commands={main_pid:m.supervisor_argv('duration30',output,plan),900001:profile,900002:profile[-8:]}
                self.ticks={p:p+7 for p in self.commands}
            def cmdline(self,pid): return self.commands.get(pid,[])
            def start_ticks(self,pid): return self.ticks.get(pid)
            def cgroup_pids(self,group): return set(self.commands) if group==cgroup else set()
            def show(self,name): return dict(ActiveState='active',MainPID=str(main_pid),InvocationID=invocation,ControlGroup=cgroup)
        ops=Ops()
        owner=dict(main_pid=main_pid,invocation_id=invocation,control_group=cgroup)
        profiler=dict(pid=900001,start_ticks=900008,command=profile,invocation_id=invocation,cgroup=cgroup)
        m.BOUND['write'](output/'profiler-start.json',profiler)
        checked('live_profiler_exact_PID_start_command_cgroup_join',m.verify_profiler(output,ops,owner,profile,require_live=True)['start']==profiler)
        for key,value in [('start_ticks',123),('command',['foreign']),('invocation_id','b'*32),('cgroup','/foreign')]:
            wrong=dict(profiler,**{key:value})
            (output/'profiler-start.json').write_text(json.dumps(wrong))
            checked('reject_profiler_'+key,rejects(lambda:m.verify_profiler(output,ops,owner,profile,require_live=True)))
        (output/'profiler-start.json').write_text(json.dumps(profiler))
        (output/'profiler-exit.json').write_text(json.dumps(dict(profiler,returncode=0,at_monotonic_ns=1)))
        checked('reject_exit_receipt_while_same_process_still_live',rejects(lambda:m.verify_profiler(output,ops,owner,profile,require_live=False)))
        del ops.commands[900001]
        del ops.ticks[900001]
        checked('exact_normal_profiler_exit_join',m.verify_profiler(output,ops,owner,profile,require_live=False)['normal_exit']['returncode']==0)
        (output/'profiler-exit.json').write_text(json.dumps(dict(profiler,returncode=-15,at_monotonic_ns=1)))
        checked('reject_profiler_signal_exit',rejects(lambda:m.verify_profiler(output,ops,owner,profile,require_live=False)))
        observed=m.ObservedOps(Ops())
        for _ in range(20): observed.show(unit)
        checked('bounded_raw_readbacks_preserve_original_values',len(observed.readbacks)==16 and observed.show(unit)==observed.original.show(unit))
        strict=m.BOUND['inherited_parent']()['identity']
        checked('original_strict_identity_accepts_exact_supervisor_command',strict(observed,unit,[ops.cmdline(main_pid)],invocation=invocation)['main_pid']==main_pid)
        checked('original_strict_identity_rejects_foreign_supervisor',rejects(lambda:strict(observed,unit,[['foreign']],invocation=invocation)))

        original_read=Path.read_text
        for fail_app in (False,True):
            case_base=base/('failure' if fail_app else 'success')
            case_base.mkdir()
            output=case_base/'duration30'
            output.mkdir()
            local=dict(plan,artifact_root=str(output.parent))
            mode='duration30'
            local_ops=Ops()
            command=m.BOUND['profile_argv']('duration30',output,plan)
            local_ops.commands[900001]=command
            local_ops.commands[900002]=command[-8:]
            local_ops.commands[main_pid]=m.supervisor_argv(mode,output,local)
            app=dict(pid=900002,start_ticks=900009,invocation_id=invocation,cgroup='0::'+cgroup+'\n',CPU_affinity=[46])
            m.BOUND['write'](output/'app-start.json',app)
            clock=[0]
            polls=[]
            class Child:
                pid=900001
                def poll(self):
                    polls.append(clock[0])
                    local_ops.commands.pop(self.pid,None)
                    local_ops.ticks.pop(self.pid,None)
                    return 0
            def fake_popen(argv,**kw):
                assert argv==command and kw==dict(close_fds=True)
                return Child()
            def sleep(seconds):
                clock[0]+=1
                if fail_app:
                    local_ops.commands.pop(900002,None)
                    local_ops.ticks.pop(900002,None)
                elif clock[0]==1:
                    m.BOUND['write'](output/'app-after-stop.json',dict(app,elapsed_from_window_seconds=32))
                elif clock[0]==2:
                    m.BOUND['write'](output/'app-terminal.json',dict(app,status='NORMAL_APPLICATION_COMPLETION'))
            def read(path,*args,**kw):
                if str(path)=='/proc/self/cgroup': return '0::'+cgroup+'\n'
                return original_read(path,*args,**kw)
            original_profile=m.BOUND['profile_argv']
            with patch.dict(m.BOUND,validate=lambda p:None,inherited_parent=lambda:dict(Ops=lambda:local_ops),
                            profile_argv=lambda requested,out,p:original_profile('duration30',out,p)), \
                 patch.dict(os.environ,INVOCATION_ID=invocation),patch.object(Path,'read_text',read), \
                 patch.object(m.subprocess,'Popen',fake_popen),patch.object(m.time,'sleep',sleep), \
                 patch.object(m.time,'monotonic',lambda:clock[0]):
                if fail_app:
                    checked('supervisor_rejects_application_loss_after_profiler_exit',rejects(lambda:m.supervise(mode,output,local)))
                    checked('failed_application_has_no_normal_supervisor_receipt',not(output/'supervisor-terminal.json').exists())
                else:
                    m.supervise(mode,output,local)
                    checked('supervisor_retains_app_after_profiler_exit_until_normal_completion',clock[0]==2 and polls[0]==0 and (output/'profiler-exit.json').exists() and (output/'supervisor-terminal.json').exists())
    result=dict(schema='grpo31_v5_native_trace_CPU_capability_supervisor_sourceproof_v3',
        status='PASS_SOURCE_AND_MOCKS_NOT_RUNTIME',CPU_affinity=[42],RAM_limit_bytes=512*2**20,
        checks=checks,seams=m.SOURCE_SEAMS,wall_seconds=time.monotonic()-began,
        source=dict(path=str(SOURCE.resolve()),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()),
        profiler_launches=0,service_launches=0,GPU_calls=0,framework_imports=0,
        fixture_scope='Pure source, fake owned PIDs/readbacks and fake profiler poll; fixture-only validate and process calls mocked. Actual unchanged runtime admission/ownership/report guards are not bypassed.',
        actual_duration_stop_survival_verified=False,actual_actor_CUDA_ownership_verified=False)
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
