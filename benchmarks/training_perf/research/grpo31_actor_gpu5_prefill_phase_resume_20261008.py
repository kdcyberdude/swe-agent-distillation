"""Separate900s full-prefill32760P+8T/native-head phase, system PID controller."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_phase_v2_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='2bebaddba836a1df65f3a39270b693ca5df73bc3cb894794fa89ae24c9f8c18b':
    raise ValueError('Frozen lifetime-corrected GPU5 phase changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'grpo31-actor-gpu5-resume-20261008-service-template-v1.json':'grpo31-actor-gpu5-prefill-resume-20261008-service-template-v1.json',
    'grpo31-actor-gpu5-resume-20261008-preparation-v2.json':'grpo31-actor-gpu5-prefill-resume-20261008-preparation-v1.json',
    'grpo31-actor-gpu5-resume-20261008-admitted-plan-v3.json':'grpo31-actor-gpu5-prefill-resume-20261008-admitted-plan-v2.json',
    'grpo31_actor_gpu5_phase_result_v1':'grpo31_actor_gpu5_prefill_phase_result_v1',
    'current31b_balanced_capacity_and_raw_short_request_complete':'current31b_full_prefill_capacity_and_raw_short_request_complete',
}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(service_import=0,gate_call=0,controller_command=0,pidfd_guard=0,controller_witness=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='grpo31_actor_gpu5_service_resume_20261008':
        node.names[0].name='grpo31_actor_gpu5_prefill_service_resume_20261008';SEAMS['service_import']+=1
    if isinstance(node,ast.Attribute) and ast.unparse(node)=='d.balanced_gate':
        node.attr='full_prefill_gate';SEAMS['gate_call']+=1
_lease=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='inherited_queue_lease')
class ControllerCommand(ast.NodeTransformer):
    def visit_Call(self,node):
        if ast.unparse(node)=="str(d.ROOT / 'benchmarks/.venv/bin/python')":
            SEAMS['controller_command']+=1;return ast.copy_location(ast.Constant('/usr/bin/python3'),node)
        return self.generic_visit(node)
ControllerCommand().visit(_lease)
_execute=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
_execute.body[0:0]=ast.parse("d.require(sys.executable == '/usr/bin/python3' and sys.version.split()[0] == '3.12.3' and callable(getattr(os, 'pidfd_open', None)) and callable(getattr(signal, 'pidfd_send_signal', None)), 'System Python exact PID cleanup features required before any launch')").body
SEAMS['pidfd_guard']+=1
for node in ast.walk(_execute):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and any(k.arg=='schema' and isinstance(k.value,ast.Constant) and k.value.value=='grpo31_actor_gpu5_prefill_phase_result_v1' for k in node.keywords):
        node.keywords.append(ast.keyword(arg='controller_interpreter',value=ast.parse("dict(executable=sys.executable, version=sys.version.split()[0], pidfd_open_callable=callable(getattr(os, 'pidfd_open', None)), pidfd_send_signal_callable=callable(getattr(signal, 'pidfd_send_signal', None)))",mode='eval').body))
        SEAMS['controller_witness']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact full-prefill/controller source seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
