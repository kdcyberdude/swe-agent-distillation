"""Append-only explicit output capacity decision; original49 controls unchanged."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
base=importlib.import_module('baseline32k-small-grpo-task49-preparation-v1')

def main():
    controls=importlib.import_module('baseline32k-small-grpo-task49-controls-v2')
    plan=base.read(HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v1.json')
    capacity=base.read(HERE/'baseline32k-small-grpo-task49-snapshot-capacity-v1.json')
    assert capacity['passed'] and capacity['proposed_owned_output_limit_bytes']<=2**30
    assert controls.BOUNDS==dict(controls.previous.BOUNDS,output_bytes=2**30)
    assert controls.work.__code__==controls.previous.work.__code__ and controls.gate.__code__==controls.previous.gate.__code__
    assert controls.work.__globals__ is controls.gate.__globals__ is controls.controls.__globals__ is controls.scope
    assert controls.scope['__file__']==controls.__file__ and controls.scope['PREP']==controls.PREP and controls.scope['gate'] is controls.gate
    result=subprocess.run([sys.executable,'-B',controls.__file__],capture_output=True,text=True,timeout=5)
    assert result.returncode==0 and json.loads(result.stdout)['GPU_Docker_framework_network_calls']==0
    plan['previous_PREP']=base.ref(HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v1.json')
    plan['schema']='baseline32k_small_GRPO_task49_continuation_readiness_PREP_v2'
    plan['controls_source']=base.ref(controls.__file__);plan['controls_limits']=controls.BOUNDS
    plan['capacity_evidence']=base.ref(HERE/'baseline32k-small-grpo-task49-snapshot-capacity-v1.json')
    plan['explicit_root_capacity_decision']='Approved1GiB owned outputs based900726784B forecast; original8GiB retained disk floor/4GiB controller/8GiB container/240s total/pytest120/bridge/pullnever preserved. No actual controls result yet.'
    plan['source_contract'].update(actual_public_controller_scope_verified=True,actual_work_and_gate_code_unchanged=True,
        one_new_owned_output_prefix=True,actual_default_off=json.loads(result.stdout))
    command=plan['planned_controls_command']
    command[command.index(controls.previous.__file__)]=controls.__file__
    command[command.index('--output')+1]=str(base.ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task49-controls-v2')
    for path in (Path(__file__),Path(controls.__file__),HERE/'baseline32k-small-grpo-task49-snapshot-capacity-v1.py',
        HERE/'baseline32k-small-grpo-task49-snapshot-capacity-v1.json',HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v1.json'):
        ref=base.ref(path);plan['canonical_selection']['source_sha256'][ref['path']]=ref['sha256']
    plan['blockers']=[x for x in plan['blockers'] if not x.startswith('Snapshot229MB')]
    output=HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v2.json';base.write(output,plan)
    print(json.dumps(dict(PREP=base.ref(output),source_contract_passed=True,GPU_Docker_framework_network_calls=0)))

if __name__=='__main__':main()
