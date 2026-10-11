"""CPU44 actual namespaces/source/closed-evidence checks, no GPU or authority."""
import ast
import copy
import json
import os
import subprocess
import sys
import time

worker=__import__('baseline32k-small-sft-window-attention-timing-worker-v1')
controller=__import__('baseline32k-small-sft-window-attention-timing-controller-v1')
root=__import__('baseline32k-small-sft-window-attention-timing-root-v1')
builder=__import__('baseline32k-small-sft-window-attention-timing-PREP-build-v1')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={44}
    began=time.monotonic();checks=[]
    def check(value,label):
        assert value,label
        checks.append(label)
    prep=builder.build();prior=worker.screen.earned()
    plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual protected metadata gate, RAM only not authority')
    mutations=0
    for field in ('policy','execution','cost','earned_native_agreement'):
        for key in plan[field]:
            bad=copy.deepcopy(plan);bad[field][key]='__changed__'
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Protected plan mutation accepted')
    check(prior['numerical_diagnostic_pass'] is False and prior['timing'] is None
        and all(r['passed'] for r in prior['candidate_native_deltas'].values()),
        'Actual closed screen native agreement and shared absolute hold coexist')
    for name in ('admission','queue_sources','identity_gate','run','main'):
        function=getattr(worker,name)
        check(function.__code__ is getattr(worker.old,name).__code__, 'Actual original '+name+' body identical')
        check(function.__globals__['AP']==worker.AP and function.__globals__['PREP']==worker.PREP
            and function.__globals__['ENTRY']==worker.ENTRY,'Actual new '+name+' routes')
    check(worker.run.__globals__['operation'] is worker.screen
        and worker.main.__globals__['run'] is worker.run,'Actual owned timing operation/child dispatch')
    check(controller.main.__code__ is controller.old.main.__code__
        and controller.main.__globals__['WORKER']==worker.ENTRY
        and controller.main.__globals__['root_identity'] is controller.root_identity,
        'Original controller body, actual child and root identity route')
    check(worker.screen.run.source_inverse_verified and root.admit.source_inverse_verified,
        'Exact minimal operation/root source inverses')
    before='    # One independent FP32 reference and one run of each implementation.\n'
    changed=worker.screen.source
    for first,after in worker.screen.edits:
        assert changed.count(first)==1;changed=changed.replace(first,after,1)
    check(before not in changed and 'oracle,_=execute(reference,fp32=True)' not in changed
        and 'numerical_diagnostic_pass=False' in changed and 'operation_numerical_qualified=False' in changed,
        'No oracle or accuracy rerun; absolute qualification remains false')
    check("for family in (native,candidate):" in changed
        and "(('native','window'),('window','native'),('native','window'))" in changed
        and 'stopped=True;break' in changed,'One untimed setup each; at most3 timing pairs; no work after slower stop')
    check(worker.EXECUTION is worker.old.EXECUTION and worker.screen.LIMITS is worker.screen.old.LIMITS,
        'Unchanged90/110/120 resources and native/window primitive arithmetic')
    paths=[worker.HERE/(worker.PREFIX+n+'-v1.py') for n in ('operation','worker','controller','root','PREP-build','CPUproof')]
    for p in paths:ast.parse(p.read_text())
    for name in ('worker','controller','root'):
        result=subprocess.run([sys.executable,str(worker.HERE/(worker.PREFIX+name+'-v1.py'))],capture_output=True,text=True,timeout=5)
        check(result.returncode==0 and json.loads(result.stdout)['default_off'],'Actual defaultoff '+name)
    check(not any(n in sys.modules for n in ('torch','transformers','triton','numpy','pynvml')),
        'No GPU/framework/AP/model or tensor payload imports/reads')
    value=dict(schema='baseline32k_small_native_window_timing_CPUproof_v1',passed=True,checks=checks,
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=44,GPU_calls=0,framework_imports=0,
        source_sha256={str(p):worker.sha(p) for p in paths},actual_AP_or_dispatch=False,
        payload_or_reference_arithmetic_rerun=False,numerical_or_current32K_qualification=False)
    proof_path=worker.HERE/(worker.PREFIX+'CPUproof-v1.json');worker.write(proof_path,value)
    prep['source_proof'][str(proof_path)]=worker.sha(proof_path);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=value['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(proof_path))))


if __name__=='__main__':main()
