"""CPU43 identity and actual allocator guard proof; no framework or authority."""
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

PREFIX = 'baseline32k-small-SFT600-observer-query600-'
worker = __import__(PREFIX+'worker-v2'); controller = __import__(PREFIX+'controller-v2')


def build():
    prep = copy.deepcopy(worker.read(worker.old.PREP))
    prep.update(schema='baseline32k_small_SFT600_query600_PREP_v2',
        job_label='baseline32k-small-SFT600-original-query600-v2')
    prep['identity_retry'] = dict(previous_label='baseline32k-small-SFT600-original-query600-v1',
        correction='Root manifest must retain original PYTORCH_ALLOC_CONF=expandable_segments:True',
        required_environment={'PYTORCH_ALLOC_CONF':'expandable_segments:True'},
        arithmetic_changed=False, original_observer_and_Bridge_changed=False)
    for name in ('worker-v2.py','controller-v2.py','CPUproof-v2.py','PREP-v1.json','CPUproof-v1.json'):
        path = worker.HERE/(PREFIX+name); prep['source_sha256'][str(path)] = worker.sha(path)
    return prep


def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}, 'CPU43/noCUDA')
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20,512*2**20))
    began = time.monotonic(); checks = []
    def check(value, label):worker.require(value,label);checks.append(label)
    prep = build(); plan = copy.deepcopy(prep)
    plan.update(default_off=False, dispatch_allowed=True,
        root_admission=dict(admitted=True,attempt_id='0'*32,review={}))
    check(prep['operation'] == worker.read(worker.old.PREP)['operation']
        and prep['cost'] == worker.read(worker.old.PREP)['cost']
        and prep['observer'] == worker.OBSERVER, 'Original operation800/830/850 and observer metadata unchanged')
    check(worker.Bridge is worker.old.Bridge and worker.bind_native is worker.old.bind_native
        and worker.run.__code__ is worker.old.run.__code__, 'Original actual Bridge/binder/run objects and native math unchanged')
    check(controller.main.__code__ is controller.old.main.__code__
        and controller.validate_observer_outputs.__code__ is controller.old.validate_observer_outputs.__code__
        and controller.main.sft600_source_inverse_verified, 'Entire original controller body and proven source inverse unchanged')
    check(controller.main.__globals__['WORKER'] == worker.ENTRY
        and controller.validate_observer_outputs.__globals__['worker'] is worker,
        'Actual controller dispatch and validation resolve worker2')
    check(worker.run.__globals__['namespace'] is worker.namespace
        and worker.namespace['guard'] is worker.guard, 'Actual inner original worker run resolves new guard namespace')
    for name in ('review_sources','rank_leases','queue_sources'):
        method = getattr(worker.guard,name)
        check(method.__globals__['ENTRY'] == worker.ENTRY and method.__globals__['AP'] == worker.AP
            and method.__globals__['PREP'] == worker.PREP, 'Actual private '+name+' routes identity2')
    with tempfile.TemporaryDirectory(prefix='.small-query600-v2-proof-',dir=worker.HERE) as directory:
        review = Path(directory)/'review.json'
        review.write_text(json.dumps(dict(additional_source_sha256={str(worker.ENTRY):worker.sha(worker.ENTRY)})))
        plan['root_admission']['review'] = dict(path=str(review),sha256=worker.sha(review))
        def read(path):return prep if Path(path) == worker.PREP else plan if Path(path) == worker.AP else worker.read(path)
        admission = FunctionType(worker.admission.__code__,dict(worker.admission.__globals__,read=read),'admission')
        check(admission(worker.AP) is plan,'Actual unchanged admission/source guard accepts new protected identity')
        for key in ('job_label','source_sha256','observer','operation','cost','identity_retry'):
            saved = plan[key]; plan[key] = '__MUTATED__'
            try:admission(worker.AP)
            except ValueError:checks.append('Actual protected '+key+' mutation rejects')
            else:raise AssertionError(key)
            finally:plan[key] = saved
        try:admission(worker.old.AP)
        except ValueError:checks.append('Actual oldAP rejected by new identity')
        else:raise AssertionError('oldAP')
    tree = ast.parse(inspect.getsource(controller.origin.main))
    allocation = [node for node in ast.walk(tree) if isinstance(node,ast.Expr)
        and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute)
        and node.value.func.attr == 'require' and any(isinstance(value,ast.Constant)
        and value.value == 'Exact frozen baseline allocation and allocator' for value in node.value.args)]
    check(len(allocation) == 1,'One actual original controller allocation guard')
    code = compile(ast.fix_missing_locations(ast.Module(body=allocation,type_ignores=[])), '<actual original allocation guard>', 'exec')
    expected = dict(CUDA_VISIBLE_DEVICES=','.join(plan['GPU_UUIDs']),PYTORCH_ALLOC_CONF='expandable_segments:True')
    def guard(environment):exec(code,dict(worker=worker,plan=plan,os=SimpleNamespace(environ=environment)))
    guard(expected); checks.append('Actual original allocator/UUID guard accepts exact corrected environment')
    for environment in (dict(CUDA_VISIBLE_DEVICES=expected['CUDA_VISIBLE_DEVICES']),
        dict(expected,PYTORCH_ALLOC_CONF=''),dict(expected,CUDA_VISIBLE_DEVICES='wrong')):
        try:guard(environment)
        except ValueError:checks.append('Actual original allocation guard rejects omitted/wrong environment')
        else:raise AssertionError('allocation guard')
    for name in ('worker','controller'):
        result = subprocess.run([sys.executable,str(worker.HERE/(PREFIX+name+'-v2.py'))],
            capture_output=True,text=True,timeout=5)
        check(result.returncode == 0 and json.loads(result.stdout)['default_off'], 'Actual defaultoff '+name+'2')
    check(not any(name in sys.modules for name in ('torch','transformers','triton','numpy','pynvml')),
        'No framework/hardware import, AP or model/data payload')
    paths = [worker.HERE/(PREFIX+name+'-v2.py') for name in ('worker','controller','CPUproof')]
    proof = dict(schema='baseline32k_small_SFT600_query600_identity_CPUproof_v2',passed=True,checks=checks,
        check_count=len(checks),protected_mutations=6,seconds=time.monotonic()-began,CPU=43,
        GPU_calls=0,framework_imports=0,AP_or_dispatch=False,model_or_data_payload_reads=False,
        prior_proof_reused=dict(path=str(worker.HERE/(PREFIX+'CPUproof-v1.json')),
            sha256=worker.sha(worker.HERE/(PREFIX+'CPUproof-v1.json'))),
        runtime600_or_overhead_or_quality_qualified=False,
        source_sha256={str(path):worker.sha(path) for path in paths})
    worker.write(worker.HERE/(PREFIX+'CPUproof-v2.json'),proof)
    worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(checks),seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(worker.HERE/(PREFIX+'CPUproof-v2.json')))))


if __name__ == '__main__':main()
