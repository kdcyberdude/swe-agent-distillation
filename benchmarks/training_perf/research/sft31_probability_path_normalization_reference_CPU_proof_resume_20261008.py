"""Tiny prospective conditional-normalization oracle/source proof; no retained arrays."""
import ast
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_probability_path_normalization_reference_resume_20261008 as worker


def main():
    began=time.monotonic();checks=[]
    def passed(label,value):assert value;checks.append(label)
    maximum,denominator,p=worker.normalized_row([-2.,.5,4.])
    m,l,q=worker.normalized_row([18.,20.5,24.])
    passed('fresh max denominator and shift invariance at same scores',maximum==4. and m==24. and denominator==l and p==q and abs(math.fsum(p)-1.)<1e-15)
    m,l,p=worker.normalized_row([0.])
    passed('single first causal row exact',m==0. and l==1. and p==[1.])
    m,l,p=worker.normalized_row([0.,0.,0.,0.])
    passed('uniform causal row exact mass',m==0. and l==4. and p==[.25]*4)
    m,l,p=worker.normalized_row([-1000.,0.])
    passed('underflow tail finite with stable shifted denominator',m==0. and l==1. and p==[0.,1.])
    original=worker.normalized_row([0.,1.,2.]);changed=worker.normalized_row([0.,1.,4.])
    wrong=[math.exp(x-original[0])/original[1] for x in [0.,1.,4.]]
    passed('old row denominator substitution explicitly fails mass',abs(math.fsum(wrong)-1.)>.5 and abs(math.fsum(changed[2])-1.)<1e-15)
    text=Path(worker.__file__).read_text();tree=ast.parse(text)
    passed('framework/GPU/model imports absent throughout reader',all(not any(s in ast.unparse(n) for s in ('import torch','from torch','triton','transformers','safetensors')) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))))
    functions={n.name:ast.unparse(n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    passed('all causal row support and fresh F64 reference source fixed',all(s in functions['analyze'] for s in ('range(0, tokens, 32)','keys[None, :] <= rows[:, None]','dtype=np.float64','maximum = np.max(scores','denominator = np.sum(weights','reference = weights / denominator')))
    passed('original exact inline statistics/gradient and failed bridge prerequisites remain',all(s in functions['admission'] for s in ('16769024','raw_F32_bits_differ','original_same_score_bridge_qualification_failed','denominator_exact','centered_delta_exact')))
    passed('no GEMM/QK recomputation or new gV accuracy gate source', 'QK_GEMM_recomputations=0' in functions['main'] and 'original_strict_gQ_gK_gV_policy_unchanged=True' in functions['main'] and 'complete_VJP_qualified=False' in functions['main'])
    observed=json.loads(subprocess.run([sys.executable,str(Path(worker.__file__))],check=True,capture_output=True,text=True,timeout=5).stdout)
    passed('positive actual default off CLI no payloads frameworks GPU',observed==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,payload_reads=0))
    passed('no numerical/model framework loaded in proof',not any(n.startswith(('numpy','torch','triton','transformers','safetensors')) for n in sys.modules))
    output=worker.HERE/'sft31_probability_path_normalization_reference_CPU_proof_v1.json'
    result=dict(schema='sft31_conditional_normalization_reference_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_affinity=[47],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(worker.__file__),Path(__file__))},
        framework_imports=0,GPU_calls=0,actual_numerical_outputs_read=False,actual_payloads_read=False,
        coverage_limit='Small stable F64 oracle and source/default-off CLI checks. Actual NumPy reference math, full source/proof binding and memory-map resource bounds require admitted execution.')
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=result['seconds'],sha256=hashlib.sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__':main()
