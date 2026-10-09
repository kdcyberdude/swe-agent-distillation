"""Full-prefill/source/controller tests; frozen original lifecycle gates reused."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_actor_gpu5_prefill_core_resume_20261008 as core
import grpo31_actor_gpu5_prefill_service_resume_20261008 as service
import grpo31_actor_gpu5_prefill_phase_resume_20261008 as phase
import grpo31_actor_gpu5_prefill_readout_resume_20261008 as reader


def inverse_constants(tree,replacements):
    inverse={new:old for old,new in replacements.items()}
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in inverse:node.value=inverse[node.value]


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    inverse=copy.deepcopy(core._tree);inverse_constants(inverse,core.REPLACEMENTS)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Import) and len(n.names)==1 and n.names[0].name=='single5090_capacity_numeric_v2':n.names[0].name='single5090_capacity_numeric_v3'
        if isinstance(n,ast.Tuple) and ast.unparse(n)=='(32760, 8, 32768)':n.elts[0].value=16384;n.elts[1].value=16384
        if isinstance(n,ast.FunctionDef) and n.name=='full_prefill_gate':n.name='balanced_gate'
    check('authority_exact_inverse_AST',ast.dump(inverse)==ast.dump(core.prior._tree))
    inverse=copy.deepcopy(service._tree);inverse_constants(inverse,service.REPLACEMENTS)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Import) and len(n.names)==1:
            if n.names[0].name=='single5090_capacity_numeric_v2':n.names[0].name='single5090_capacity_numeric_v3'
            elif n.names[0].name=='grpo31_actor_gpu5_prefill_core_resume_20261008':n.names[0].name='grpo31_actor_gpu5_core_resume_20261008'
    check('service_exact_inverse_AST',ast.dump(inverse)==ast.dump(service.prior._tree))
    inverse=copy.deepcopy(phase._tree);inverse_constants(inverse,phase.REPLACEMENTS)
    execute=next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    execute.body.pop(0)
    for n in ast.walk(execute):
        if isinstance(n,ast.Call):n.keywords=[k for k in n.keywords if k.arg!='controller_interpreter']
    lease=next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='inherited_queue_lease')
    class OldCommand(ast.NodeTransformer):
        def visit_Constant(self,n):
            if n.value=='/usr/bin/python3':return ast.copy_location(ast.parse("str(d.ROOT / 'benchmarks/.venv/bin/python')",mode='eval').body,n)
            return n
    OldCommand().visit(lease)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Import) and len(n.names)==1 and n.names[0].name=='grpo31_actor_gpu5_prefill_service_resume_20261008':n.names[0].name='grpo31_actor_gpu5_service_resume_20261008'
        if isinstance(n,ast.Attribute) and ast.unparse(n)=='d.full_prefill_gate':n.attr='balanced_gate'
    check('phase_exact_inverse_AST_including_lease_lifetime',ast.dump(inverse)==ast.dump(phase.prior._tree))
    inverse=copy.deepcopy(reader._tree);inverse_constants(inverse,reader.REPLACEMENTS)
    admit=next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='admit')
    admit.body=[n for n in admit.body if 'Actual system Python cleanup-feature witness differs' not in ast.unparse(n)]
    for n in ast.walk(inverse):
        if isinstance(n,ast.Import) and len(n.names)==1:
            if n.names[0].name=='grpo31_actor_gpu5_prefill_core_resume_20261008':n.names[0].name='grpo31_actor_gpu5_core_resume_20261008'
            elif n.names[0].name=='grpo31_actor_gpu5_prefill_phase_resume_20261008':n.names[0].name='grpo31_actor_gpu5_phase_v2_resume_20261008'
        if isinstance(n,ast.Attribute) and ast.unparse(n)=='core.full_prefill_gate':n.attr='balanced_gate'
    check('reader_exact_inverse_AST_original_density_and_admission_unchanged',ast.dump(inverse)==ast.dump(reader.prior._tree))
    sys.path.insert(0,str(core.ADAPTERS))
    import single5090_capacity_numeric_v2 as numeric
    body=numeric.request_body()
    check('original_V2_full_prefill_body_exact32760P8T',len(body['prompt'])==32760 and body['prompt']==[2]+[235]*32759
        and body['max_tokens']==8 and body['ignore_eos'] is True and body['temperature']==body['top_p']==1
        and body['seed']==42 and body['logprobs']==0)
    response={'model':body['model'],'choices':[{'index':0,'prompt_token_ids':body['prompt'],'token_ids':list(range(8)),
        'logprobs':{'token_logprobs':[-1.]*8},'finish_reason':'length'}],
        'usage':{'prompt_tokens':32760,'completion_tokens':8,'total_tokens':32768}}
    check('unchanged_original_V2_response_math_and_counts',numeric.verify_response(response,body)['combined_tokens']==32768)
    for name,change in [('wrong_output_count',lambda x:x['choices'][0]['token_ids'].pop()),
        ('wrong_prompt_count',lambda x:x['choices'][0]['prompt_token_ids'].pop()),
        ('nonfinite_density',lambda x:x['choices'][0]['logprobs']['token_logprobs'].__setitem__(0,float('nan'))),
        ('wrong_total_usage',lambda x:x['usage'].update(total_tokens=32767))]:
        value=copy.deepcopy(response);change(value)
        try:numeric.verify_response(value,body)
        except ValueError:check(name+'_rejected',True)
        else:raise AssertionError(name)
    check('both_actual_request_and_installed_observer_import_V2',service.SEAMS['numeric_import']==1
        and core.SEAMS['numeric_import']==2 and '16640' not in ast.unparse(core._tree))
    check('original_V2_allocator_observer_256rowbound_and_free_bound',any(isinstance(n,ast.Constant) and n.value==256
        for n in ast.walk(next(n for n in numeric._tree.body if isinstance(n,ast.FunctionDef) and n.name=='record')))
        and numeric.peak_free_bound(100,50,70)==80)
    execute=next(n for n in phase._tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    predicate=compile(ast.Expression(body=copy.deepcopy(execute.body[0].value.args[0])),'<pidfd-feature-guard>','eval')
    def guarded(executable='/usr/bin/python3',version='3.12.3',openfd=True,signalfd=True):
        return eval(predicate,dict(sys=SimpleNamespace(executable=executable,version=version),
            os=SimpleNamespace(pidfd_open=(lambda:None) if openfd else None),
            signal=SimpleNamespace(pidfd_send_signal=(lambda:None) if signalfd else None)))
    check('precise_system_controller_feature_guard_passes',guarded() is True)
    for name,kw in [('venv_controller',{'executable':str(core.ROOT/'benchmarks/.venv/bin/python')}),
        ('wrong_version',{'version':'3.12.2'}),('no_pidfd_open',{'openfd':False}),('no_pidfd_signal',{'signalfd':False})]:
        check(name+'_fails_before_launch',guarded(**kw) is False)
    for module in (phase,reader):
        done=subprocess.run(['/usr/bin/python3',module.__file__],capture_output=True,text=True,timeout=10,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
        value=json.loads(done.stdout)
        check(module.__name__+'_default_off_no_GPU',done.returncode==0 and value['GPU_calls']==0)
    reused=[]
    for name,digest,count in [
        ('grpo31-actor-gpu5-resume-20261008-cpu-proof-v1.json','aaf60e186692da6d113416910cdf46813d8d3bad958b40150386ac528844c174',37),
        ('grpo31-actor-gpu5-resume-20261008-cpu-proof-v2.json','ed961c7a9bbfe417fe48e1202d6274c702f839a8116726e3a48be323dc108cb6',13),
        ('grpo31-actor-gpu5-readout-resume-20261008-cpu-proof-v1.json','e917983eb48bb2b48ccd5e2b16be282dcc1bf378b7b780b0c6a313da8df34daa',23),
        ('grpo31-actor-gpu5-readout-resume-20261008-cpu-proof-v2.json','d884528650e2ca9bcaf6ecc917ecdfc3da3ea7e37bf388b560d04514b4b39e49',4),
        ('grpo31-actor-gpu5-readout-resume-20261008-cpu-proof-v3.json','65385188c9a1aa53c3e305b99232eb0c3f0cf96997191e2b2a3cd8946cda6251',13)]:
        p=HERE/name;check(name+'_frozen_reuse',hashlib.sha256(p.read_bytes()).hexdigest()==digest and json.loads(p.read_text())['checks']==count)
        reused.append({'path':str(p),'sha256':digest,'checks':count})
    check('stdlib_only_no_frameworks',not any(n in sys.modules for n in ['torch','triton','vllm','numpy','transformers']))
    result={'schema':'grpo31_actor_GPU5_full_prefill_CPU_proof_v1','status':'PASS','checks':len(checks),'passed_checks':checks,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'reused_frozen_checks':reused,'GPU_calls':0,'service_launches':0,
        'framework_imports':0,'actual_future_outcome_reads':0,'model_payload_reads':0,
        'coverage_limit':'Exact source inverses, original numeric V2 scalar/body gates, controller feature guard and default-off checks. Full future archive/lifecycle readout remains source-reviewed, not a fabricated successful runtime fixture.'}
    with Path(output).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'checks':len(checks),'seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))


if __name__=='__main__':main(sys.argv[1])
