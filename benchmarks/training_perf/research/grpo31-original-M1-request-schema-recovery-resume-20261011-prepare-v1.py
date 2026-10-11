"""Source preparation only: no authority, model payload or actual actions."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-request-schema-recovery-resume-20261011-';R='grpo31-original-M1-owner-ready-recovery-resume-20261011-'
F=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11F'
NATIVE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
ACTUAL=[F/'manifest.json',F/'M1/owner-ready.json',F/'resident/resident-pp0-359610.json',
    F/'resident/request-pp0-359610-366433ff15589ad4b01d88e53a4b13dac2d9381891b90fef415de40658dbb9a4.json',
    F/'startup/resident-decode-startup-359610-16a0d926-5510-458c-b152-0d03b3cbc079.json',F/'startup-parent-failure-v1.json',
    H/'grpo31-original-M1-owner-ready-root-resume-20261011-runtime-authority-v1.json']
PROTOCOL=[NATIVE/'v1/engine/input_processor.py',NATIVE/'utils/__init__.py',NATIVE/'v1/engine/output_processor.py',
    NATIVE/'entrypoints/serve/engine/serving.py',NATIVE/'entrypoints/openai/chat_completion/serving.py',
    NATIVE/'model_executor/layers/layernorm.py',NATIVE/'model_executor/model_loader/base_loader.py',NATIVE/'model_executor/parameter.py',
    ROOT/'grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py',ROOT/'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py']

def ref(path):
    path=Path(path);assert 0<path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    private=json.loads((H/(R+'preparation-v1.json')).read_bytes());parent=json.loads((H/(R+'parent-preparation-v1.json')).read_bytes())
    packet={name:ref(H/(P+name)) for name in ('runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    packet.update({name:private['packet'][name] for name in ('core-v1.py','Dynamo-CPU-v1.py')})
    source=dict(parent['source_sha256'])
    extra=[H/(R+name) for name in ('parent-preparation-v1.json','proof-v1.py','proof-v1.json')]+ACTUAL+PROTOCOL
    for spec in list(packet.values())+[ref(path) for path in extra]:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    recovery=dict(scope='native internal ID random suffix and resident activation nonce semantics; kernel boot UUID retained',
        actual_failed_F_records=[ref(path) for path in ACTUAL],native_protocol_sources=[ref(path) for path in PROTOCOL],
        exact_body_SHA256='3afa1746f825596660c12d257e27373ce8ea26d0e8137d2073d86ac6f26f2166',
        internal_ID_policy='exact authorized external ID plus hyphen and eight lowercase hexadecimal characters',
        resident_boot_policy='live original resident-hook activation nonce; exact resident/request PID invocation/content joined to startup kernel UUID',
        math_graph_capture_cleanup_unchanged=True)
    private.update(packet=packet,source_sha256=source,source_count=len(source),source_proof_passed=True,dispatch_ready=False,
        native_request_schema_recovery=recovery,predecessor_private_preparation=ref(H/(R+'preparation-v1.json')),
        source_proof=dict(path=str(H/(P+'proof-v1.json')),scope='Actual retained F native request/resident/startup dictionaries; hypothetical completed capture in RAM only'))
    private['startup_admission_template']['private_preparation']['path']=str(H/(P+'preparation-v1.json'))
    private['exact_runtime_outputs']['generated_site_SHA256']=packet['site-v1.py']['sha256']
    private['future_assembly_command']=['/usr/bin/python3','-B',str(H/(P+'assembly-v1.py')),'--build','--admission','<fresh startup authority>','--runtime-admission','<fresh runtime authority>']
    private['future_service_command']=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),str(H/(P+'worker-v1.py')),'--worker','--manifest','<fresh exact manifest>']
    private['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'worker-v1.py'))]
    path=H/(P+'preparation-v1.json');path.write_text(json.dumps(private,indent=2)+'\n')
    parent.update(packet=packet,source_sha256=dict(source),source_count=len(source),source_proof_passed=True,dispatch_ready=False,
        predecessor_parent_preparation=ref(H/(R+'parent-preparation-v1.json')),source_proof=private['source_proof'],native_request_schema_recovery=recovery)
    parent['private_assembly_preparation']=ref(path);parent['source_sha256'][str(path.relative_to(ROOT))]=parent['private_assembly_preparation']['sha256'];parent['source_count']=len(parent['source_sha256'])
    permit=parent['future_root_parent_permit'];permit['parent_preparation']['path']=str(H/(P+'parent-preparation-v1.json'))
    for field,name in (('independent_parent_review','independent-review-v1.json'),('startup_admission','root-startup-admission-v1.json'),('lease_and_availability_authority','root-lease-and-availability-v1.json')):permit[field]['path']=str(H/(P+name))
    parent['queue_preparation']['command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py')),'--execute','--permit','<fresh exact permit>','--permit-sha','<exact SHA>']
    parent['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py'))]
    (H/(P+'parent-preparation-v1.json')).write_text(json.dumps(parent,indent=2)+'\n')

if __name__=='__main__':main()
