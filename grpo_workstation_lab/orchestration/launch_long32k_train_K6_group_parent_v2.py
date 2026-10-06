"""Exact fresh actor2 owner and terminal balanced-capacity guard; root-only execution."""
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import launch_long32k_train_K6_group_parent_v1 as previous
ROOT,LAB=previous.ROOT,previous.LAB
PACKET=LAB/'reports/long32k_train_K6_group_v2_CPU_candidate.json'
CAPACITY=LAB/'experiments/WARM5090BALANCED32KCAPACITY3'
CAPACITY_UNIT='grpo-lab-warm5090balanced32kcapacity3.service'
OWNER=(575127,5743746,'a20fd8087afd45aab933e2672414d876')
require,old,p=previous.require,previous.old,previous.p
_ADMISSION_PINS=None


def selected_snapshot(candidate):
    owner,selected=previous.actors.selected_snapshot(candidate)
    require((owner['main_pid'],owner['main_start_ticks'],owner['invocation_id'])==OWNER,
        'Exact originally admitted fresh actor2 required')
    return owner,selected


actors=SimpleNamespace(actor=previous.actors.actor,PACKET=previous.actors.PACKET,
    selected_snapshot=selected_snapshot)


def build():
    global _ADMISSION_PINS
    candidate,m,pins=previous.build()
    for relative in ('orchestration/launch_long32k_train_K6_group_parent_v2.py',
        'tests/test_long32k_train_K6_group_v2.py','adapters/long32k_train_K6_group_entry_v2.py'):
        pins['grpo_workstation_lab/'+relative]=p.sha(LAB/relative)
    m['command'][3]=str(LAB/'adapters/long32k_train_K6_group_entry_v2.py')
    m['resource_request']['timeout_seconds']=12600
    m['remaining_actor_runtime_required_seconds']=12780
    m['controller_deadline_seconds']=12500
    m.update(required_original_actor_owner={'main_pid':OWNER[0],'main_start_ticks':OWNER[1],
        'invocation_id':OWNER[2]},capacity3_terminal_cleanup_required_when_namespace_exists=True)
    _ADMISSION_PINS=pins
    return candidate,m,pins


def check_capacity_receipt(result,proof,owner,caller):
    require(result['status']=='actual_warm_actor_balanced32768_capacity_pass' and
        result['input_tokens']==16384 and result['output_tokens']==16384 and
        result['usage']=={'prompt_tokens':16384,'completion_tokens':16384,'total_tokens':32768} and
        result['finish_reason']=='length' and result['optimizer_steps']==0,'Actual balanced serving capacity required')
    require(proof['kind']=='actual_warm_actor_balanced32768_capacity_terminal_cleanup_v1' and
        proof['status']=='pass' and proof['original_caller_owner']==caller and proof['original_actor_owner']==owner and
        proof['actual_native_all3PP_join_verified'] is True and proof['caller_terminal_confirmed'] is True and
        proof['caller_cgroup_gone'] is True and proof['caller_lease_ended'] is True,
        'Exact positive terminal capacity2/native-all3PP cleanup receipt required')


def runtime_gate(owner,path=None):
    gate,amendment=previous.runtime_gate(owner,path)
    require(gate['actual_actor_remaining_seconds']>=12780,
        'Actor remaining runtime below12780s; root must record a bounded runtime-only amendment')
    if CAPACITY.exists():
        caller=old.load(CAPACITY/'parent_owned_v1.json');proof_path=CAPACITY/'parent_actual_capacity_terminal_cleanup_v1.json'
        proof=old.load(proof_path);result=old.load(CAPACITY/'result.json')
        check_capacity_receipt(result,proof,owner,caller)
        require(proof['actual_capacity_result_sha256']==p.sha(CAPACITY/'result.json'),'Actual capacity result changed')
        props=p.Ops().show(CAPACITY_UNIT)
        require(props.get('ActiveState') in ('inactive','failed') and
            props.get('InvocationID') in ('',caller['invocation_id']) and
            not (Path('/sys/fs/cgroup')/caller['control_group'].lstrip('/')).exists(),'Original capacity2 caller still active')
        state=old.load(old.lease.STATE)
        rows=[x for x in state['leases'] if x.get('id')==CAPACITY.name and x.get('unit')==CAPACITY_UNIT and
            x.get('main_pid_at_launch')==str(caller['main_pid'])]
        require(len(rows)==1 and (rows[0].get('ended') is True or rows[0].get('state_at_launch')=='ended') and
            not any(x.get('id')==CAPACITY.name for x in state['active_lab_jobs']),'Exact capacity2 lease not ended')
        old.parent.verify_pins(proof.get('source_and_raw_sha256',{}))
        require(_ADMISSION_PINS is not None,'Exact source manifest must be built before runtime admission')
        _ADMISSION_PINS.update(proof.get('source_and_raw_sha256',{}))
        for name in ('manifest.json','parent_owned_v1.json','result.json','parent_actual_capacity_terminal_cleanup_v1.json'):
            artifact=CAPACITY/name;_ADMISSION_PINS[str(artifact.relative_to(ROOT))]=p.sha(artifact)
        gate['capacity3_terminal_native_join_cleanup_sha256']=p.sha(proof_path)
    return gate,amendment


_scope={**previous.__dict__,'PACKET':PACKET,'actors':actors,'build':build,'runtime_gate':runtime_gate,'__file__':__file__}
main=FunctionType(previous.main.__code__,_scope)


if __name__=='__main__':main()
