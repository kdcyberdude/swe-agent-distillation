"""Build only owned source preparation. No root authority or dispatch."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-root-dispatch-prep-resume-20261011-'
R='grpo31-original-M1-runtime-next-resume-20261011-'
def ref(path):
    path=Path(path);assert 0<path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
    parent_path=H/(R+'parent-preparation-v1.json');parent=json.loads(parent_path.read_bytes())
    packet={name:ref(H/(P+name)) for name in ('helper-v1.py','wrapper-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    source=dict(parent['source_sha256']);source[str(parent_path.relative_to(ROOT))]=ref(parent_path)['sha256']
    extra=[H/(R+'proof-v1.py'),H/(R+'proof-v1.json'),H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v3.py',
        H/'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py']
    for row in list(packet.values())+[ref(p) for p in extra]:source[str(Path(row['path']).relative_to(ROOT))]=row['sha256']
    row=dict(schema='grpo31_original_M1_root_dispatch_source_preparation_v1',default_off=True,source_proof_passed=True,
        dispatch_ready=False,packet=packet,source_sha256=source,source_count=len(source),runtime_parent_preparation=ref(parent_path),
        runtime_private_preparation=ref(H/(R+'preparation-v1.json')),runtime_source_proof=ref(H/(R+'proof-v1.json')),
        source_proof_path=str(H/(P+'proof-v1.json')),resource_limits=parent['future_root_resource_limits'],
        coordinator='/usr/bin/python3',child_interpreter=str(ROOT/'benchmarks/.venv/bin/python'),
        default_off_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py'))],
        future_assembly_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py')),'--assemble','--startup-admission','<fresh root JSON>',
            '--runtime-admission','<fresh separate root JSON>','--manifest-id','<RESUMHEADPP1…>','--port','<root port>','--output','<exact same-ID manifest.json>'],
        future_queue_command=['/usr/bin/python3','-B',str(H/(P+'wrapper-v1.py')),'--execute','--permit','<fresh exact parent permit>','--permit-sha','<exact SHA>'],
        expected_original_request=dict(original_body_sha256='3afa1746f825596660c12d257e27373ce8ea26d0e8137d2073d86ac6f26f2166',
            seed=2026092902,max_tokens=2048,temperature=1,top_p=1,top_k=0,min_p=0,n=1,episode_replay=False),
        required_fresh_root_bindings=['Independent source+wrapper review','Exact startup/runtime authorities and current diagnostic/model/native-library refs',
            'Sealed manifest with complete published source union and PREP self pins','Original parent root permit including new wrapper hash review',
            'Exclusive physicalGPU0 UUID/queue/leases/port/CPUs/RAM/disk and API-capable system-Python coordinator'],
        qualification=dict(actual_startup=False,actual_request=False,actual_graph_operands=False,numerical=False,fit=False,whole_GRPO_cycle=False,gain=False))
    (H/(P+'preparation-v1.json')).write_text(json.dumps(row,indent=2)+'\n')
if __name__=='__main__':main()
