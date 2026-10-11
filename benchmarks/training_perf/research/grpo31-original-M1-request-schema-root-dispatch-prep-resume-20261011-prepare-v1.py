"""Fresh held dispatch source map; no root authority or runtime action."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-request-schema-root-dispatch-prep-resume-20261011-';R='grpo31-original-M1-request-schema-recovery-resume-20261011-'
Q='grpo31-original-M1-owner-ready-root-dispatch-prep-resume-20261011-'

def ref(path):
    path=Path(path);assert 0<path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    parent_path=H/(R+'parent-preparation-v1.json');parent=json.loads(parent_path.read_bytes())
    previous=json.loads((H/(Q+'preparation-v1.json')).read_bytes())
    packet={name:ref(H/(P+name)) for name in ('helper-v1.py','wrapper-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    source=dict(parent['source_sha256'])
    for path,digest in previous['source_sha256'].items():
        assert path not in source or source[path]==digest
        source[path]=digest
    extra=[parent_path,H/(R+'proof-v1.json'),H/(Q+'preparation-v1.json'),H/(Q+'proof-v1.py'),H/(Q+'proof-v1.json')]
    # Explicit demonstrated imports/metadata of the unchanged physical prelaunch fixture.
    extra += [ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1MEGASTART11B/manifest.json',
        H/'grpo31-root-bounded-startup-resume-20261011-parent-permit-v2.json',
        H/'grpo31-private-startup-entry-recovery-independent-resume-20261011-review-v1.json',
        H/'grpo31-root-bounded-startup-resume-20261011-startup-admission-v2.json',
        H/'grpo31-root-bounded-startup-resume-20261011-lease-and-availability-v2.json',
        H/'grpo31-private-startup-parent-independent-resume-20261011-lock-composition-v2.json',
        H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v2.py']
    for spec in list(packet.values())+[ref(p) for p in extra]:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    label='RESUMHEADPP1M1CAP11G';output=ROOT/'grpo_workstation_lab/experiments'/label/'manifest.json'
    row=dict(schema='grpo31_original_M1_root_dispatch_source_preparation_v1',default_off=True,source_proof_passed=True,
        dispatch_ready=False,packet=packet,source_sha256=source,source_count=len(source),runtime_parent_preparation=ref(parent_path),
        runtime_private_preparation=ref(H/(R+'preparation-v1.json')),runtime_source_proof=ref(H/(R+'proof-v1.json')),
        predecessor_dispatch_preparation=ref(H/(Q+'preparation-v1.json')),source_proof_path=str(H/(P+'proof-v1.json')),
        resource_limits=parent['future_root_resource_limits'],coordinator='/usr/bin/python3',child_interpreter=str(ROOT/'benchmarks/.venv/bin/python'),
        default_off_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py'))],
        future_assembly_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py')),'--assemble','--startup-admission','<fresh exact startup JSON>',
            '--runtime-admission','<separate fresh runtime JSON>','--manifest-id',label,'--port','18797','--output',str(output)],
        future_queue_command=['/usr/bin/python3','-B',str(H/(P+'wrapper-v1.py')),'--execute','--permit','<fresh exact parent permit>','--permit-sha','<exact SHA>'],
        compiler_origin_screen=previous['compiler_origin_screen'],expected_original_request=previous['expected_original_request'],
        owner_schema_guard=parent['owner_readiness_recovery'],native_request_schema_guard=parent['native_request_schema_recovery'],
        required_fresh_root_bindings=['Independent new source/helper/wrapper review','PrivatePREP79738B and fresh current startup/runtime authorities',
            'Complete published source union/PREP self pins/current model/native library/diagnostic/lifecycle/disk guards',
            'New parent permit/wrapper review and exclusive GPU0 UUID/port18797/original resources'],
        qualification=dict(actual_request=False,actual_graph_operands=False,numerical=False,fit=False,wholecycle=False,gain=False))
    (H/(P+'preparation-v1.json')).write_text(json.dumps(row,indent=2)+'\n')

if __name__=='__main__':main()
