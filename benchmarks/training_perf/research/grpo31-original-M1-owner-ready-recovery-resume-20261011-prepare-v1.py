"""Build only the new identity/source preparation; no authority or actual actions."""
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-owner-ready-recovery-resume-20261011-';R='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'

def ref(path):
    path=Path(path);assert 0<path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    private=json.loads((H/(R+'preparation-v1.json')).read_bytes());parent=json.loads((H/(R+'parent-preparation-v1.json')).read_bytes())
    packet={name:ref(H/(P+name)) for name in ('runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    # Core and CPU fixture remain the exact frozen selected compiler providers.
    packet.update({name:private['packet'][name] for name in ('core-v1.py','Dynamo-CPU-v1.py')})
    source=dict(parent['source_sha256'])
    extra=[H/(R+'parent-preparation-v1.json'),H/(R+'proof-v1.py'),H/(R+'proof-v1.json'),
        ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11E/startup-parent-owned-v1.json',
        ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11E/startup-parent-failure-v1.json']
    for spec in list(packet.values())+[ref(p) for p in extra]:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    private.update(packet=packet,source_sha256=source,source_count=len(source),source_proof_passed=True,dispatch_ready=False)
    private['predecessor_private_preparation']=ref(H/(R+'preparation-v1.json'))
    private['startup_admission_template']['private_preparation']['path']=str(H/(P+'preparation-v1.json'))
    private['source_proof']=dict(path=str(H/(P+'proof-v1.json')),scope='Actual E owner schema plus original identity function; no live operations')
    private['owner_readiness_recovery']=dict(actual_owner_identity_fields=['unit','main_pid','main_start_ticks','invocation_id','control_group'],
        original_allowed_command_identity_guard=True,retained_owner=ref(extra[3]),retained_failure=ref(extra[4]),aliases_added=False)
    private['exact_runtime_outputs']['generated_site_SHA256']=packet['site-v1.py']['sha256']
    private['future_assembly_command']=['/usr/bin/python3','-B',str(H/(P+'assembly-v1.py')),'--build','--admission','<fresh startup authority>','--runtime-admission','<separate fresh runtime authority>']
    private['future_service_command']=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),str(H/(P+'worker-v1.py')),'--worker','--manifest','<fresh exact manifest>']
    private['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'worker-v1.py'))]
    private_path=H/(P+'preparation-v1.json');private_path.write_text(json.dumps(private,indent=2)+'\n')
    parent.update(packet=packet,source_sha256=dict(source),source_count=len(source),source_proof_passed=True,dispatch_ready=False,
        predecessor_parent_preparation=ref(H/(R+'parent-preparation-v1.json')),source_proof=private['source_proof'],owner_readiness_recovery=private['owner_readiness_recovery'])
    private_ref=ref(private_path);parent['private_assembly_preparation']=private_ref
    parent['source_sha256'][str(private_path.relative_to(ROOT))]=private_ref['sha256'];parent['source_count']=len(parent['source_sha256'])
    permit=parent['future_root_parent_permit'];permit['parent_preparation']['path']=str(H/(P+'parent-preparation-v1.json'))
    for field,name in (('independent_parent_review','independent-review-v1.json'),('startup_admission','root-startup-admission-v1.json'),('lease_and_availability_authority','root-lease-and-availability-v1.json')):permit[field]['path']=str(H/(P+name))
    parent['queue_preparation']['command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py')),'--execute','--permit','<fresh exact permit>','--permit-sha','<exact SHA>']
    parent['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py'))]
    (H/(P+'parent-preparation-v1.json')).write_text(json.dumps(parent,indent=2)+'\n')

if __name__=='__main__':main()
