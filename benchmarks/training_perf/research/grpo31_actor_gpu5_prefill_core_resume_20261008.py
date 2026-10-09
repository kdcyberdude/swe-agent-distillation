"""Distinct full-prefill32760P+8T capacity authority, original numeric V2."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_core_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='6d0ee427f6cb072cf54c8efca26f3b8d8deb307aa8971274f9bbddc7ae46e582':
    raise ValueError('Frozen GPU5 authority changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'single5090_current31b_gpu5_actor_resume_20261008':'single5090_current31b_gpu5_prefill_actor_resume_20261008',
    'grpo31_gpu5_actor_resume_20261008':'grpo31_gpu5_prefill_actor_resume_20261008',
    'grpo31-actor-gpu5-resume-20261008-source-packet-v1.json':'grpo31-actor-gpu5-prefill-resume-20261008-source-packet-v1.json',
    'grpo31_gpu5_actor_source_packet_v1':'grpo31_gpu5_prefill_actor_source_packet_v1',
    'grpo31_current_balanced_capacity_result_v1':'grpo31_current_full_prefill_capacity_result_v1',
    'actual_current31b_balanced_capacity_pass':'actual_current31b_full_prefill_capacity_pass',
    "diagnostic.balanced_gate(diagnostic_capacity_spec, artifact / 'manifest.json')":
        "diagnostic.full_prefill_gate(diagnostic_capacity_spec, artifact / 'manifest.json')",
}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(numeric_import=0,counts=0,gate_name=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='single5090_capacity_numeric_v3':
        node.names[0].name='single5090_capacity_numeric_v2';SEAMS['numeric_import']+=1
    if isinstance(node,ast.Tuple) and ast.unparse(node)=='(16384, 16384, 32768)':
        node.elts[0].value=32760;node.elts[1].value=8;SEAMS['counts']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='balanced_gate':
        node.name='full_prefill_gate';SEAMS['gate_name']+=1
if SEAMS!={**{value:1 for value in REPLACEMENTS},'numeric_import':2,'counts':1,'gate_name':1}:
    raise ValueError('Exact full-prefill authority seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
_preflight=preflight


def preflight(path,role=None,runtime=False):
    value=_preflight(path,role,runtime)
    require(value['diagnostic_role']=='actor' and value['resource_request']['timeout_stop_seconds']==20,
        'GPU5 full-prefill actor-only authority and exact stop bound')
    return value
