"""Source and scalar-index proof only; no Torch imports or GPU qualification."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H=Path(__file__).parent
CANDIDATE=H/'baseline32k-large-banded-prefill-candidate-v1.py'
NATIVE=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gemma4_banded_attention.py')
OUT=H/'baseline32k-large-banded-prefill-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)
spec=importlib.util.spec_from_file_location('streamed',CANDIDATE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=CANDIDATE.read_bytes();tree=ast.parse(raw)
check('no_framework_import',not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(x in ast.unparse(n) for x in ('torch','triton')) for n in ast.walk(tree)))
check('no_tensor_transfer_sync_values_or_inplace_writes',not any(isinstance(n,ast.Attribute) and n.attr in ('cpu','item','synchronize','copy_','masked_fill_') for n in ast.walk(tree)))
s=NATIVE.read_text();check('pinned_original_native_source',hashlib.sha256(NATIVE.read_bytes()).hexdigest()=='43666b3dfdab4f0c12b0c2ac2054c3f61cc39f89112f363635eace4941c30beb')
n=ast.parse(s);mask=next(x for x in n.body if isinstance(x,ast.FunctionDef) and x.name=='_block_mask')
check('actual_native_mask_equation', '(ki > qi) & (ki <= qi + w)' in ast.get_source_segment(s,mask) and '>= w' in ast.get_source_segment(s,mask))
cases=[]
for S,w in [(1,1),(7,8),(8,8),(9,8),(17,8),(33,16),(257,1024),(1024,1024),(1025,1024),(31488,1024),(31629,1024),(32768,1024)]:
    blocks=m.block_contract(S,w)
    check('query_once_'+str((S,w)),sum(q1-q0 for q0,q1,k0,k1 in blocks)==S and all(blocks[i][1]==blocks[i+1][0] for i in range(len(blocks)-1)))
    sampled=set(range(S)) if S<100 else {0,S-1,*[j for j in (w-1,w,w+1,2*w-1,2*w) if j<S]}
    for qi in sampled:
        q0,q1,k0,k1=next(b for b in blocks if b[0]<=qi<b[1]);block=q0//w;localq=qi-q0
        # Evaluate EXACT original _block_mask base and first-block phantom gate.
        native={block*w-w+ki for ki in range(2*w) if ki>localq and ki<=localq+w and (block!=0 or ki>=w)}
        native={j for j in native if 0<=j<S}
        streamed={ki for ki in range(k0,k1) if ki<=qi and ki>qi-w}
        check('native_absolute_band_'+str((S,w,qi)),native==streamed)
    cases.append(dict(sequence=S,window=w,blocks=len(blocks),maximum_keys=max(k1-k0 for q0,q1,k0,k1 in blocks),sampled_queries=len(sampled)))
# Head repeat and block partition retain every permitted q/head/key contraction
# exactly once; this is the gradient routing contract, not numerical GPU gradients.
for S,w in [(9,4),(17,8)]:
    native={};candidate={}
    for qi in range(S):
        for head in range(32):
            for ki in range(max(0,qi-w+1),qi+1):
                key=(head//2,ki);native[key]=native.get(key,0)+1
    for q0,q1,k0,k1 in m.block_contract(S,w):
        for qi in range(q0,q1):
            for head in range(32):
                for ki in range(k0,k1):
                    if ki<=qi and ki>qi-w:
                        key=(head//2,ki);candidate[key]=candidate.get(key,0)+1
    check('grouped_KV_gradient_coordinate_multiplicity_'+str((S,w)),native==candidate)
for S,w in [(0,1024),(32769,1024),(1,0),(1,1025),(1.0,1),(1,True)]:
    try:m.block_contract(S,w)
    except AssertionError:check('invalid_contract_reject_'+str((S,w)),True)
    else:raise AssertionError('invalid shape/window accepted')
factory=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='create_candidate');core=next(x for x in factory.body if isinstance(x,ast.FunctionDef))
check('same_seven_arg_native_core_ABI',[x.arg for x in core.args.args]==['query','key','value','w','scaling','dropout','num_key_value_groups'])
check('native_predicate_not_replaced_or_router_mutated',not any(isinstance(x,ast.Name) and x.id in ('ALL_ATTENTION_FUNCTIONS','_mask_is_plain_band') for x in ast.walk(tree)))
check('native_sdpa_policy_and_autograd_ops', 'scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout, scale=scaling)' in ast.unparse(core) and 'enable_gqa' not in ast.unparse(core) and 'sdpa_kernel' not in ast.unparse(core))
result=subprocess.run([sys.executable,'-B',str(CANDIDATE)],capture_output=True,text=True,timeout=5)
check('defaultoff_no_framework',result.returncode==0 and json.loads(result.stdout)['framework_imports']==0)
result=subprocess.run([sys.executable,'-B',str(CANDIDATE),'--run'],capture_output=True,text=True,timeout=5)
check('unadmitted_cli_run_rejected',result.returncode==2)
output=dict(schema='baseline32k_large_banded_prefill_CPUproof_v1',passed=True,checks=checks,index_cases=cases,
    candidate_sha256=hashlib.sha256(raw).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_source_sha256=hashlib.sha256(NATIVE.read_bytes()).hexdigest(),
    candidate_FW_GPU=False,candidate_BW_GPU=False,numerical_accuracy=None,model_integration=False,
    scope='Scalar absolute-band and grouped gradient-coordinate proof only; no native numerical or allocator/performance measurement')
OUT.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),candidate_sha256=output['candidate_sha256'])))
