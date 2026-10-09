"""Fresh full-prefill phase; sole HTTP logprob-token representation correction."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_prefill_phase_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='5b36a4be2bbca27ff6c729021be2a59289b8986f87c52e3c1369665e82a40148':
    raise ValueError('Frozen completed full-prefill phase changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'grpo31-actor-gpu5-prefill-resume-20261008-service-template-v1.json':'grpo31-prefill-tokenids-resume-20261008-service-template-v1.json',
    'grpo31-actor-gpu5-prefill-resume-20261008-preparation-v1.json':'grpo31-prefill-tokenids-resume-20261008-preparation-v1.json',
    'grpo31-actor-gpu5-prefill-resume-20261008-admitted-plan-v2.json':'grpo31-prefill-tokenids-resume-20261008-admitted-plan-v2.json',
}
SEAMS={name:0 for name in REPLACEMENTS};SEAMS['HTTP_token_representation']=0
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
body=next(node for node in _tree.body if isinstance(node,ast.FunctionDef) and node.name=='short_body')
value=body.body[0].value
if not isinstance(value,ast.Call) or ast.unparse(value.func)!='dict' or any(k.arg=='return_tokens_as_token_ids' for k in value.keywords):
    raise ValueError('One exact original short request control seam required')
value.keywords.append(ast.keyword(arg='return_tokens_as_token_ids',value=ast.Constant(True)))
SEAMS['HTTP_token_representation']+=1
if any(count!=1 for count in SEAMS.values()):raise ValueError('Exact fresh request/path seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
