"""Default-off current original-request actor controller, private B1 extension only."""
import ast
import hashlib
from pathlib import Path

_h=Path(__file__).resolve().parent
_old='e2b-grpo-private-expand-actor-resume-20261011-'
_new='e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'
_path=_h/(_old+'worker-v1.py');_raw=_path.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='2625e8dba6130a15f68eaa9976a0775a9ee630b4fd8551ea45749fd4f9098214':raise ValueError('Exact current actor controller')
_original=_raw.decode()
_changes=(("PREFIX = '"+_old+"'","PREFIX = '"+_new+"'"),
    ("EXTENSION = RUNTIME.stem+'.PrivateExpandGraphWitness'","EXTENSION = RUNTIME.stem+'.PrivateB1GraphWitness'"),
    ('e2b_private_registered_expand_actor_pair_plan_v1','e2b_B1_base_epilogue_actor_pair_plan_v1'),
    ('e2b_private_registered_expand_actor_pair_runtime_v1','e2b_B1_base_epilogue_actor_pair_runtime_v1'),
    ('eligible_expand_arithmetic_changed=True','eligible_base_epilogue_arithmetic_changed=True'),
    ('One fresh native/private registered-expand graph1 actor, original prompt/seed/512cap/native head/nonzero adapter/sampler/q/RNG/commit and cleanup guards. Eligible expand arithmetic is the component-supported candidate; native fallback covers other calls. No real episode, reward, K6, learner/update, controlled gain or quality claim.',
     'One fresh native/private B1 base+epilogue graph1 actor, original prompt/seed/512cap/native head/nonzero adapter/sampler/q/RNG/commit and cleanup. Native shrink and current GPU packing/slot-selection costs are retained. Diagnostic actual-operand phase excludes performance; unprofiled pair needs a reviewed actual-operand prerequisite. No real episode, reward, K6, learner/update, controlled gain or quality claim.'))
_source=_original
for _a,_b in _changes:
    if _source.count(_a)!=1:raise ValueError('One current controller identity seam')
    _source=_source.replace(_a,_b,1)
_inverse=_source
for _a,_b in reversed(_changes):_inverse=_inverse.replace(_b,_a,1)
if _inverse!=_original:raise ValueError('Whole current actor inverse; original requests/ownership/resource/cleanup preserved')
_node=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
_main_guard=ast.get_source_segment(_source,_node)
exec(compile(_source.replace(_main_guard,'',1),__file__+':current_actor_identity_inverse','exec'),globals())
_current_gate=current_gate
_binding_sha=hashlib.sha256((_h/(_new+'binding-v1.py')).read_bytes()).hexdigest()

def current_gate(plan,preparation,preparation_ref):
    boot=_current_gate(plan,preparation,preparation_ref)
    require(plan['fusion_phase'] in ('represented_operands','unprofiled_pair')
        and plan['fusion_operation_readout']==preparation['fusion_operation_readout'],
        'Exact operation evidence and separately root-admitted actor phase')
    operation=metadata(plan['fusion_operation_readout'])
    require(operation['passed'] is True,'Actual affected synthetic operation prerequisite')
    if plan['fusion_phase']=='unprofiled_pair':
        numerical=metadata(plan['fusion_numerical_prerequisite'])
        require(numerical['passed'] is True and numerical['binding_sha256']==_binding_sha
            and numerical['original_identity']==preparation['original_contract']['identity']
            and numerical['actual_post_request_GPU_replay_operands'] is True
            and numerical['native_candidate_FP32_conditioning_passed'] is True,
            'Separately reviewed actual original actor represented operands before unprofiled timing')
    else:require(plan['fusion_numerical_prerequisite'] is None,'Capture phase does not claim prior actor qualification')
    return boot

def check_binding(row,arm,require_eligible=False):
    require(row['arm']==arm and row['actual_classic_constructor_seen'] is True and row['immutable_until_process_exit'] is True
        and row['binding_sha256']==_binding_sha and row['runtime_sha256']==hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
        'Current B1 binding origin, actual constructor and lifetime')
    require(row['installed'] is (arm=='candidate'),'Actual native/candidate installed state')
    if arm=='candidate':
        require(row['operator']=='vllm_e2b_B1_base_epilogue_actor_v1::linear'
            and type(row['eligible_calls']) is int and type(row['native_fallback_calls']) is int
            and row['native_fallback_calls']>=0 and row['current_B_packing_and_GPU_slot_routing'] is True
            and row['native_shrink_and_packing_in_actor_timing'] is True,'Current registered operation/packing/shrink counters')
        if require_eligible:require(row['eligible_calls']>0,'No current eligible B1 capture call was observed')

if __name__=='__main__':main()
