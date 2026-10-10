"""Build only new held source preparation; no root authority or runtime action."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-'
R='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
Q='grpo31-original-M1-root-dispatch-prep-resume-20261011-'

def ref(path):
    path=Path(path);assert 0<path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    parent_path=H/(R+'parent-preparation-v1.json');parent=json.loads(parent_path.read_bytes())
    packet={name:ref(H/(P+name)) for name in ('helper-v1.py','wrapper-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md','Dynamo-CPU-v2.py')}
    source=dict(parent['source_sha256']);source[str(parent_path.relative_to(ROOT))]=ref(parent_path)['sha256']
    extra=[H/(R+'proof-v1.json'),H/(Q+'preparation-v1.json'),H/(Q+'proof-v1.py'),H/(Q+'proof-v1.json'),
        H/(Q+'helper-v1.py'),H/(Q+'wrapper-v1.py'),
        H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v3.py',
        H/'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py']
    cpu_path=H/(P+'root-Dynamo-CPU-result-v2.json');cpu=json.loads(cpu_path.read_bytes())
    assert cpu['passed'] is True and cpu['native_vLLM_Marlin_FULLgraph_qualified'] is False
    extra.append(cpu_path)
    for spec in list(packet.values())+[ref(path) for path in extra]:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    label='RESUMHEADPP1M1CAP11E';output=ROOT/'grpo_workstation_lab/experiments'/label/'manifest.json'
    row=dict(schema='grpo31_original_M1_root_dispatch_source_preparation_v1',default_off=True,source_proof_passed=True,
        dispatch_ready=False,packet=packet,source_sha256=source,source_count=len(source),runtime_parent_preparation=ref(parent_path),
        runtime_private_preparation=ref(H/(R+'preparation-v1.json')),runtime_source_proof=ref(H/(R+'proof-v1.json')),
        predecessor_dispatch_preparation=ref(H/(Q+'preparation-v1.json')),source_proof_path=str(H/(P+'proof-v1.json')),
        resource_limits=parent['future_root_resource_limits'],coordinator='/usr/bin/python3',
        child_interpreter=str(ROOT/'benchmarks/.venv/bin/python'),
        default_off_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py'))],
        future_assembly_command=['/usr/bin/python3','-B',str(H/(P+'helper-v1.py')),'--assemble','--startup-admission','<fresh root startup JSON>',
            '--runtime-admission','<fresh separate runtime JSON>','--manifest-id',label,'--port','18795','--output',str(output)],
        future_queue_command=['/usr/bin/python3','-B',str(H/(P+'wrapper-v1.py')),'--execute','--permit','<fresh exact parent permit>',
            '--permit-sha','<exact SHA>'],
        compiler_origin_screen=dict(source=packet['Dynamo-CPU-v2.py'],actual_passed=True,actual_receipt=ref(cpu_path),
            command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1',
            str(ROOT/'benchmarks/.venv/bin/python'),'-B',str(H/(P+'Dynamo-CPU-v2.py')),'--run','--output',str(H/(P+'root-Dynamo-CPU-result-v2.json'))],
            scope='Outer/inlined CPU MethodType compiler-origin only; actual native Marlin FULLgraph held',
            CPU=46,RAM_GiB=4,wall_seconds=45,V1_entry_only_reproduction_failed=True),
        expected_original_request=dict(original_body_sha256='3afa1746f825596660c12d257e27373ce8ea26d0e8137d2073d86ac6f26f2166',
            seed=2026092902,max_tokens=2048,temperature=1,top_p=1,top_k=0,min_p=0,n=1,episode_replay=False),
        required_fresh_root_bindings=['Independent new helper/wrapper review','Actual CPU compiler-origin receipt and native compiler/capture hold',
            'Exact startup privatePREP67447B and runtime authorities/current model/native/source/lifecycle refs',
            'Sealed manifest complete published source union and PREP self pins','New wrapper/parent/source review in fresh original parent permit',
            'Exclusive GPU0 UUID/port18795/CPUs/RAM/disk/API-capable system-Python coordinator'],
        qualification=dict(actual_startup=False,actual_request=False,actual_graph_operands=False,numerical=False,fit=False,whole_GRPO_cycle=False,gain=False))
    (H/(P+'preparation-v1.json')).write_text(json.dumps(row,indent=2)+'\n')

if __name__=='__main__':main()
