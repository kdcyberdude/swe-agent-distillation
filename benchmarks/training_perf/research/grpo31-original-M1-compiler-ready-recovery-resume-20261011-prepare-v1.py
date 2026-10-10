"""Source-only held packet builder; creates no root authority or runtime outputs."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
C='grpo31-original-M1-runtime-next-resume-20261011-'
E='grpo31-original-M1-runtime-next-resume-20261011-'

def ref(path):
    path=Path(path);assert path.stat().st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def emit(path,row):path.write_text(json.dumps(row,indent=2)+'\n')

def main():
    packet={name:ref(H/(P+name)) for name in ('core-v1.py','Dynamo-CPU-v1.py','runtime-v1.py','assembly-v1.py','worker-v1.py','site-v1.py','parent-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    old=json.loads((H/(C+'parent-preparation-v1.json')).read_bytes())
    source=dict(old['source_sha256'])
    capture=json.loads((H/'grpo31-original-M1-capture-next-resume-20261011-preparation-v1.json').read_bytes())
    for path,digest in capture['source_sha256'].items():source[str(Path(path).relative_to(ROOT))]=digest
    extra=[H/(C+'parent-preparation-v1.json'),H/(C+'parent-v1.py'),H/(C+'proof-v1.py'),
           H/(E+'proof-v1.py'),H/'grpo31-original-M1-capture-next-resume-20261011-core-v1.py',
           H/'grpo31-original-M1-capture-next-resume-20261011-proof-v1.py',
           H/'grpo31-original-M1-capture-next-resume-20261011-preparation-v1.json',
           H/'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json',
           H/'grpo31-root-bounded-startup-resume-20261011-root-actual-startup-witness-v3.json',
           H/'grpo31-root-bounded-startup-resume-20261011-root-owned-recovery-result-v3b.json']
    vllm=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    extra.extend(vllm/x for x in ('entrypoints/serve/engine/serving.py','entrypoints/openai/chat_completion/serving.py','entrypoints/openai/chat_completion/protocol.py'))
    extra.append(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py')
    for spec in list(packet.values())+[ref(p) for p in extra]:source[str(Path(spec['path']).relative_to(ROOT))]=spec['sha256']
    private=json.loads((H/(E+'preparation-v1.json')).read_bytes())
    private.update(packet=packet,source_sha256=source,source_count=len(source),default_off=True,dispatch_ready=False,source_proof_passed=True)
    private['predecessor_private_preparation']=ref(H/(E+'preparation-v1.json'))
    private['startup_admission_template']['private_preparation']['path']=str(H/(P+'preparation-v1.json'))
    private['source_proof']=dict(path=str(H/(P+'proof-v1.json')),scope='Composed CPU-only diagnostic seams; actual request/native graph export/calibration held')
    private['future_assembly_command']=['/usr/bin/python3','-B',str(H/(P+'assembly-v1.py')),'--build','--admission','<fresh root startup authority>','--runtime-admission','<separate fresh root runtime authority>']
    private['future_service_command']=['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),str(H/(P+'worker-v1.py')),'--worker','--manifest','<fresh exact manifest>']
    private['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'worker-v1.py'))]
    private['exact_runtime_outputs']['generated_site_SHA256']=packet['site-v1.py']['sha256']
    private['source_assembly']['accessors']=['assembly.activation_tree()','assembly.site_tree(private_diagnostic)',
        'assembly.worker_tree()','assembly.build(startup_admission_spec,runtime_admission_spec)',
        'assembly.start_site(manifest)','assembly.run_worker(manifest)']
    private['compiler_readiness_recovery']=dict(registered_private_namespace=True,actual_Dynamo_CPU_test_passed=False,HTTP_ready_deadline_from_parent_start_seconds=270,POST_retries=0)
    private['private_runtime']=dict(scope='One unchanged original first-ACTING2048-body; no episode/K6 replay',
        phase='ACTING',represented_tensor_bytes=150528,max_binary_plus_companion_bytes=1048576,
        request_wall_seconds=30,HTTP_response_bytes=1048576,capture_once=True,calibration_eligible=False,
        graph_coverage='Required actual FULL/M1 native postprepare/replay/copy completion; not earned by CPU proof',
        original_operand=ref(H/'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json'),
        request_body_sha256='3afa1746f825596660c12d257e27373ce8ea26d0e8137d2073d86ac6f26f2166',
        coordinator='/usr/bin/python3',child_interpreter=str(ROOT/'benchmarks/.venv/bin/python'),
        fresh_runtime_admission_required=True,prior_startup_and_cleanup=[ref(extra[8]),ref(extra[9])])
    private['remaining_holds']=[dict(gate=g,held=True) for g in ('Independent composed source review','Fresh root diagnostic/model/native/startup/runtime/manifest/parent permit/queue/leases','Actual native graph compiler/custom-op retention and same real request operands','Actual Torch CPU compiler-origin test and native vLLM/Marlin FULLgraph remain held','Actual once-only capture digest/readout; no numerical calibration yet','Fit/full GRPO cycle/genuine learner/quality/performance')]
    emit(H/(P+'preparation-v1.json'),private)
    parent=copy.deepcopy(old);parent.update(packet=packet,source_sha256=dict(source),source_count=len(source),source_proof_passed=True,dispatch_ready=False)
    private_ref=ref(H/(P+'preparation-v1.json'));parent['private_assembly_preparation']=private_ref
    parent['source_sha256'][str(Path(private_ref['path']).relative_to(ROOT))]=private_ref['sha256'];parent['source_count']=len(parent['source_sha256'])
    parent['predecessor_parent_preparation']=ref(H/(C+'parent-preparation-v1.json'))
    parent['source_proof']=private['source_proof'];parent['private_runtime']=private['private_runtime']
    permit=parent['future_root_parent_permit'];permit['parent_preparation']['path']=str(H/(P+'parent-preparation-v1.json'))
    permit['independent_parent_review']['path']=str(H/(P+'independent-review-v1.json'))
    permit['startup_admission']['path']=str(H/(P+'root-startup-admission-v1.json'))
    permit['lease_and_availability_authority']['path']=str(H/(P+'root-lease-and-availability-v1.json'))
    parent['queue_preparation']['command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py')),'--execute','--permit','<fresh exact parent permit>','--permit-sha','<exact SHA>']
    parent['default_off_command']=['/usr/bin/python3','-B',str(H/(P+'parent-v1.py'))]
    parent['held']=[x['gate'] for x in private['remaining_holds']]
    emit(H/(P+'parent-preparation-v1.json'),parent)

if __name__=='__main__':main()
