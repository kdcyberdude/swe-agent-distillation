"""Source-only one-operation BF16P delta proof; no GPU numerical qualification."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys

H=Path(__file__).parent
OLD=H/'baseline32k-D512-GQA-decode-layout-candidate-v2.py'
NEW=H/'baseline32k-D512-GQA-decode-BF16P-candidate-v3.py'
OUT=H/'baseline32k-D512-GQA-decode-BF16P-CPUproof-v3.json'
CORE=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/triton/language/core.py')
PAIRS=[("        # No BF16 probability conversion and no default TF32 approximation.\n        output=output*alpha[:,None]+tl.dot(probabilities,v.to(tl.float32),input_precision='ieee')",
        "        # BF16 probabilities and native BF16 V; tensor-core FP32 accumulation.\n        output=output*alpha[:,None]+tl.dot(probabilities.to(tl.bfloat16),v,out_dtype=tl.float32)"),
       ('group8 heads, unreplicated KV, stableFP32 online/split merge, FP32 IEEE probability*V',
        'group8 heads, unreplicated KV, stableFP32 online/split merge, BF16 probability*BF16 V with FP32 dot accumulator')]
def module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
checks=[]
def check(name, condition):
    assert condition,name
    checks.append(name)
resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
old,new=module(OLD),module(NEW);original=OLD.read_text();candidate=NEW.read_text()
check('frozen_layout2_source',hashlib.sha256(OLD.read_bytes()).hexdigest()=='676b45027dc12113aad01da7784c3c235579cf355f1a9273ff9df82e01c5ea1f')
inverse=candidate
for before,after in reversed(PAIRS):
    assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
check('exact_whole_source_inverse_only_pv_and_label',inverse==original)
check('kernel_inverse_single_pv_statement',new.KERNEL_SOURCE.replace(PAIRS[0][1],PAIRS[0][0],1)==old.KERNEL_SOURCE)
check('tolerances_limits_compiler_pins_unchanged',new.TOLS==old.TOLS and new.LIMITS==old.LIMITS and new.CORE_SHA==old.CORE_SHA and new.NVIDIA_SHA==old.NVIDIA_SHA)
old_ast,new_ast=ast.parse(original),ast.parse(candidate)
for name in ('validate_geometry','validate_KV_layout','create_candidate'):
    a=next(n for n in old_ast.body if isinstance(n,ast.FunctionDef) and n.name==name)
    b=next(n for n in new_ast.body if isinstance(n,ast.FunctionDef) and n.name==name)
    check(name+'_AST_unchanged',ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False))
check('run_inputs_seed_reference_control_and_measurements_unchanged',ast.dump(ast.parse(candidate.replace(PAIRS[1][1],PAIRS[1][0],1)).body[-2],include_attributes=False)==ast.dump(old_ast.body[-2],include_attributes=False))
k=ast.parse(new.KERNEL_SOURCE);partial=next(n for n in k.body if isinstance(n,ast.FunctionDef) and n.name=='_partial')
dots=[n for n in ast.walk(partial) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='dot']
check('exact_qk_and_pv_two_dot_operations',len(dots)==2)
pv=next(n for n in dots if ast.unparse(n.args[0])=='probabilities.to(tl.bfloat16)')
check('BF16_probabilities_native_V_FP32_dot_output',ast.unparse(pv.args[1])=='v' and {x.arg:ast.unparse(x.value) for x in pv.keywords}=={'out_dtype':'tl.float32'})
check('no_denominator_or_merge_precision_change',ast.unparse(next(n for n in k.body if isinstance(n,ast.FunctionDef) and n.name=='_merge'))==ast.unparse(next(n for n in ast.parse(old.KERNEL_SOURCE).body if isinstance(n,ast.FunctionDef) and n.name=='_merge')))
compile(new.KERNEL_SOURCE,'<unexecuted Triton BF16P>','exec',dont_inherit=True)
check('embedded_kernel_parses_without_framework_import',True)
core_raw=CORE.read_bytes();check('actual_Triton_core_source_pin',hashlib.sha256(core_raw).hexdigest()==new.CORE_SHA)
dot=next(n for n in ast.parse(core_raw).body if isinstance(n,ast.FunctionDef) and n.name=='dot')
check('actual_dot_API_supports_BF16_and_FP32_output','bfloat16' in ast.get_docstring(dot) and 'out_dtype' in [a.arg for a in dot.args.args] and any(ast.unparse(d)=='float32' for d in dot.args.defaults))
layout_proof=json.loads((H/'baseline32k-D512-GQA-decode-layout-CPUproof-v2.json').read_text())
check('reuse_pinned_CPU_layout_address_proof',layout_proof['passed'] and layout_proof['candidate_sha256']==hashlib.sha256(OLD.read_bytes()).hexdigest() and len(layout_proof['cases'])==24)
for args,code in [([],0),(['--unknown'],2),(['--run'],1)]:
    result=subprocess.run([sys.executable,'-B',str(NEW),*args],capture_output=True,text=True,timeout=5)
    check('CLI_defaultoff_and_missing_required_'+str(args),result.returncode==code)
    if not args:check('defaultoff_reports_zero_framework_operations',json.loads(result.stdout)['GPU_operations']==0)
output=dict(schema='baseline32k_D512_BF16P_CPUproof_v3',passed=True,checks=checks,source_pairs=PAIRS,
    candidate_sha256=hashlib.sha256(NEW.read_bytes()).hexdigest(),layout2_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
    CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),kernel_source_sha256=hashlib.sha256(new.KERNEL_SOURCE.encode()).hexdigest(),
    resource=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,no_framework_GPU_import_or_launch=True,
    qualifier='Source inverse/API/layout proof only; BF16P numerical errors, Triton lowering/resources and actual performance unknown')
OUT.write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(checks),candidate_sha256=output['candidate_sha256'])))
