"""Exact new HTTP representation seam; retained failure metadata only."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_prefill_tokenids_phase_resume_20261008 as phase
import grpo31_prefill_tokenids_readout_resume_20261008 as reader
d=phase.d


def spec(path):
    return dict(path=str(path),sha256=d.sha(path))


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    inverse=copy.deepcopy(phase._tree)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in phase.REPLACEMENTS.values():
            n.value={v:k for k,v in phase.REPLACEMENTS.items()}[n.value]
    body=next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='short_body').body[0].value
    body.keywords=[k for k in body.keywords if k.arg!='return_tokens_as_token_ids']
    check('phase_inverse_exact_except_one_HTTP_control_and_three_paths',ast.dump(inverse)==ast.dump(phase.prior._tree))
    inverse=copy.deepcopy(reader._tree)
    for n in ast.walk(inverse):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in reader.REPLACEMENTS.values():
            n.value={v:k for k,v in reader.REPLACEMENTS.items()}[n.value]
        if isinstance(n,ast.Import) and len(n.names)==1 and n.names[0].name=='grpo31_prefill_tokenids_phase_resume_20261008':
            n.names[0].name='grpo31_actor_gpu5_prefill_phase_resume_20261008'
    check('reader_inverse_exact_original_nativehead_controls_tolerances_unchanged',ast.dump(inverse)==ast.dump(reader.prior._tree))
    old=phase.prior.short_body();new=phase.short_body()
    check('request_difference_sole_return_tokens_as_token_ids_true',new==dict(old,return_tokens_as_token_ids=True)
        and 'return_tokens_as_token_ids' not in old)
    binder=d.ADAPTERS/'live_sampler_binding_v1.py'
    function=next(n for n in ast.parse(binder.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='bind_http_completion')
    request_gate=next(n.value.args[0] for n in function.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and len(n.value.args)==2 and isinstance(n.value.args[1],ast.Constant) and n.value.args[1].value=='HTTP request controls missing')
    compiled=compile(ast.Expression(body=copy.deepcopy(request_gate)),'<unchanged-original-request-gate>','eval')
    response={'model':new['model']}
    passes=lambda request:eval(compiled,dict(request_body=request,response=response))
    check('unchanged_original_request_gate_rejects_missing_old_control',passes(old) is False)
    check('unchanged_original_request_gate_accepts_proposed_exact_body',passes(new) is True)
    for name,value in [('false',False),('integer',1),('none',None)]:
        changed=dict(new,return_tokens_as_token_ids=value)
        check('token_representation_'+name+'_rejected',passes(changed) is False)
    check('all_sampler_tool_thinking_seed_controls_unchanged',all(new[k]==v for k,v in old.items()))
    for module in (phase,reader):
        result=subprocess.run(['/usr/bin/python3',module.__file__],capture_output=True,text=True,timeout=10,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
        check(module.__name__+'_default_off_no_GPU',result.returncode==0 and json.loads(result.stdout)['GPU_calls']==0)
    proof=d.read(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-cpu-proof-v1.json')
    check('earlier25checks_exact_source_inverse_reused',proof['status']=='PASS' and proof['checks']==25
        and d.sha(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-cpu-proof-v1.json')=='6d835adc570011495fbd7066c88c8d240980acf26f52d249f3db37ab10b9a6bd')
    check('stdlib_only_no_framework',not any(n in sys.modules for n in ('torch','numpy','transformers','vllm','triton')))
    paths=[Path(phase.__file__),Path(reader.__file__),Path(__file__),binder,
        Path(phase.prior.__file__),Path(reader.prior.__file__),
        HERE/'grpo31-actor-gpu5-prefill-resume-20261008-cpu-proof-v1.json']
    record=dict(schema='grpo31_prefill_tokenids_HTTP_source_CPU_proof_v1',status='PASS',checks=len(checks),passed_checks=checks,
        created_utc=datetime.now(timezone.utc).isoformat(),source_sha256={str(p):d.sha(p) for p in paths},
        reused_frozen_checks=spec(paths[-1]),CPU_affinity=sorted(os.sched_getaffinity(0)),
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,service_launches=0,framework_imports=0,actual_future_outcome_reads=0,
        coverage_limit='Exact inverse AST, one original strict request predicate and scalar body/source/default-off guards. No actual future service, tokenization, full native-head/density or archive runtime qualification; no retained response modified.')
    out=HERE/'grpo31-prefill-tokenids-resume-20261008-cpu-proof-v1.json';d.write(out,record)
    print(json.dumps(dict(proof=spec(out),checks=record['checks'],wall_seconds=record['wall_seconds'],peak_RSS_bytes=record['peak_RSS_bytes'])))


if __name__=='__main__':main()
