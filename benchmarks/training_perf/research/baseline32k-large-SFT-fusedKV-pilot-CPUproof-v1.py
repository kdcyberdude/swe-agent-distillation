"""CPU43 source-inverse/guard/scalar diagnostic proof, no framework or payload."""
import copy
import inspect
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType

worker=__import__('baseline32k-large-SFT-fusedKV-pilot-worker-v1')
controller=__import__('baseline32k-large-SFT-fusedKV-pilot-controller-v1')
builder=__import__('baseline32k-large-SFT-fusedKV-pilot-PREP-build-v1')


def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43},'CPU43/noCUDA')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));began=time.monotonic();checks=[]
    def check(value,label):worker.require(value,label);checks.append(label)
    def rejects(function,label):
        try:function()
        except (ValueError,AssertionError):checks.append(label)
        else:raise AssertionError(label)
    prep=builder.build();plan=copy.deepcopy(prep)
    plan.update(default_off=False,dispatch_allowed=True,root_admission=dict(admitted=True,
        attempt_id='0'*32,review={}))
    check(worker.validate_plan(prep,plan) is plan,'Actual original capacity/protected pilot operation guard')
    mutations=0
    for field in ('operation','cost','observer','pilot','comparison_policy','baseline','artifact_ledger'):
        for key in plan[field]:
            bad=copy.deepcopy(plan);bad[field][key]='__MUTATED__'
            rejects(lambda bad=bad:worker.validate_plan(prep,bad),'Actual protected '+field+'.'+key)
            mutations+=1
    for name in ('admission','queue_sources','rank_leases'):
        namespace=getattr(worker,name).__globals__
        check(namespace['AP'] == worker.AP and namespace['PREP'] == worker.PREP and namespace['ENTRY'] == worker.ENTRY,
            'Actual private '+name+' route')
    check(worker.old.native.ENTRY != worker.ENTRY and worker.old.native.AP != worker.AP,'Original pinned worker/admission identity unchanged')
    bridge=worker.Bridge(plan,worker.HERE,0,sink=lambda *args:None)
    bound=worker.bind_run(bridge)
    check(bound.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,
        'Complete actual native worker/controller source inverses')
    check(controller.main.__globals__['WORKER'] == worker.ENTRY
        and controller.main.__globals__['validate_pilot'] is controller.validate_pilot,
        'Actual original controller dispatch and post-counter-stop diagnostics resolve new worker')
    inner=dict(zip(bound.__code__.co_freevars,(cell.cell_contents for cell in bound.__closure__)))['function']
    check(inner.__globals__['_pilot_provider'].__self__ is bridge and inner.__globals__['rank_leases'] is worker.rank_leases
        and inner.__globals__['_observer_stage'] == worker.STAGE,'Actual bound provider/lease and exact one-update stop')
    provider=bridge.provider()
    check(provider.LENGTHS == worker.candidate.native().LENGTHS and callable(provider.create),
        'Actual original attention_binding LENGTHS/create interface facade')
    before_core,before_pointwise,_=worker.candidate.native().sources()
    core,pointwise,_=worker.candidate.sources();inverse=core
    for before,after in reversed(((worker.candidate.BEFORE,worker.candidate.AFTER),
        (worker.candidate.LEDGER_BEFORE,worker.candidate.LEDGER_AFTER),(worker.candidate.RETURN_BEFORE,worker.candidate.RETURN_AFTER))):
        inverse=inverse.replace(after,before,1)
    check(inverse == before_core and pointwise == before_pointwise,'Actual candidate native-core inverse and unchanged FW/pointwise/local arithmetic')
    check('BM=64, BN=64, BK=32, num_warps=8' in inspect.getsource(worker.candidate.contraction),
        'Frozen original64x64w8/BK32 launch, no tuning variant')
    check(all(value == dict(launches=10080,replaced_mm_calls=322560,replaced_group_adds=141120)
        for value in prep['artifact_ledger']['per_rank_expected'])
        and prep['artifact_ledger']['all6_global_fusion_launches'] == 60480
        and prep['artifact_ledger']['all6_replaced_mm_calls'] == 1935360,'All6 exact126querytiles/two-pass fusion artifact ledger')
    with tempfile.TemporaryDirectory(prefix='.fusedKV-pilot-proof-',dir=worker.HERE) as directory:
        path=worker.old.native.Path(directory)/'review.json'
        path.write_text(json.dumps(dict(additional_source_sha256={str(worker.ENTRY):worker.sha(worker.ENTRY)})))
        plan['root_admission']['review']=dict(path=str(path),sha256=worker.sha(path))
        def read(path):return prep if path == worker.PREP else plan if path == worker.AP else worker.read(path)
        admit=FunctionType(worker.admission.__code__,dict(worker.admission.__globals__,read=read),'admission')
        check(admit(worker.AP) is plan,'Actual inherited Python endpoint/source admission guard')
        rejects(lambda:admit(worker.old.AP),'Old capacityAP cannot launch new candidate')
    for label in ('parameter','exp_avg','exp_avg_sq'):
        check(controller.accept(label,True,4,0,2,0)['passed'],'Actual scalar '+label+' same represented state accepts')
        check(controller.accept(label,True,0,0,0,0)['passed'],'Actual scalar '+label+' structural zero accepts')
        check(not controller.accept(label,True,0,1,0,1)['passed'],'Actual scalar '+label+' finite wrong-zero rejects')
        check(not controller.accept(label,True,4,4,2,2)['passed'],'Actual scalar '+label+' finite wrong-scale rejects')
        check(not controller.accept(label,False,4,0,2,0)['passed'] and not controller.accept(label,True,4,math.nan,2,0)['passed'],
            'Actual scalar '+label+' nonfinite rejects')
        check(json.loads(json.dumps(controller.accept(label,True,4,math.nan,2,0),allow_nan=False))['finite'] is False,
            'Actual scalar '+label+' nonfinite evidence remains JSON-safe unknown')
        check(json.loads(json.dumps(controller.summarize([controller.accept(label,False,4,0,2,0)]),allow_nan=False))['passed'] == 0,
            'Actual scalar '+label+' nonfinite distribution retains failed unknown')
    for name in ('worker','controller'):
        result=subprocess.run([sys.executable,str(worker.HERE/(worker.PREFIX+name+'-v1.py'))],capture_output=True,text=True,timeout=5)
        check(result.returncode == 0 and json.loads(result.stdout)['default_off'],'Actual defaultoff '+name)
    check(not any(name in sys.modules for name in ('torch','transformers','triton','numpy','pynvml')),'No framework/GPU/model/state payload imports or reads')
    paths=[worker.HERE/(worker.PREFIX+name+'-v1.py') for name in ('worker','controller','PREP-build','CPUproof')]
    value=dict(schema='baseline32k_large_SFT_fusedKV_pilot_CPUproof_v1',passed=True,checks=checks,check_count=len(checks),
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=43,GPU_calls=0,framework_imports=0,
        AP_or_dispatch=False,model_or_tensor_payload_reads=False,actual_GPU_or_state_numerical_qualified=False,
        actual_state_tensor_math_not_executed=True,source_sha256={str(path):worker.sha(path) for path in paths})
    worker.write(worker.HERE/(worker.PREFIX+'CPUproof-v1.json'),value);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=value['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(worker.HERE/(worker.PREFIX+'CPUproof-v1.json')))))


if __name__ == '__main__':main()
