"""Distinct strict full-prefill capacity and unchanged neutral native-head readout."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_readout_v3_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='a94a8f6222c0ee11d70c6b8500078841d7eb0ef86679ade7dc55fc269745c4d7':
    raise ValueError('Frozen actor-only strict reader changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_phase_resume_20261008_v3':'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_prefill_phase_resume_20261008_v2',
    'grpo31-actor-gpu5-resume-20261008-admitted-plan-v3.json':'grpo31-actor-gpu5-prefill-resume-20261008-admitted-plan-v2.json',
    'grpo31_actor_gpu5_phase_result_v1':'grpo31_actor_gpu5_prefill_phase_result_v1',
    'current31b_balanced_capacity_and_raw_short_request_complete':'current31b_full_prefill_capacity_and_raw_short_request_complete',
    'grpo31_gpu5_actor_phase_independent_readout_v1':'grpo31_gpu5_prefill_actor_phase_independent_readout_v1',
    'CURRENT_ACTOR_EPOCH_CAPACITY_AND_NEUTRAL_NATIVE_HEAD_ADMITTED':'CURRENT_ACTOR_EPOCH_FULL_PREFILL_CAPACITY_AND_NEUTRAL_NATIVE_HEAD_ADMITTED',
}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(core_import=0,phase_import=0,gate_call=0,controller_witness=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import) and len(node.names)==1:
        if node.names[0].name=='grpo31_actor_gpu5_core_resume_20261008':
            node.names[0].name='grpo31_actor_gpu5_prefill_core_resume_20261008';SEAMS['core_import']+=1
        elif node.names[0].name=='grpo31_actor_gpu5_phase_v2_resume_20261008':
            node.names[0].name='grpo31_actor_gpu5_prefill_phase_resume_20261008';SEAMS['phase_import']+=1
    if isinstance(node,ast.Attribute) and ast.unparse(node)=='core.balanced_gate':
        node.attr='full_prefill_gate';SEAMS['gate_call']+=1
_admit=next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='admit')
for index,node in enumerate(_admit.body):
    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and any(isinstance(x,ast.Constant) and x.value=='Completed actor-only diagnostic witness required' for x in node.value.args):
        _admit.body[index+1:index+1]=ast.parse("require(result['controller_interpreter'] == dict(executable='/usr/bin/python3', version='3.12.3', pidfd_open_callable=True, pidfd_send_signal_callable=True), 'Actual system Python cleanup-feature witness differs')").body
        SEAMS['controller_witness']+=1;break
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact full-prefill readout seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
