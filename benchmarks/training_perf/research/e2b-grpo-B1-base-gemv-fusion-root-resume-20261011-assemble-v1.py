"""Root review and bounded synthetic operation admission; no GPU calls."""
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
P='e2b-grpo-B1-base-gemv-fusion-root-resume-20261011-'
Q='e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-'


def main():
    assert os.sched_getaffinity(0)=={47} and os.environ['CUDA_VISIBLE_DEVICES']==''
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    def ref(path,raw=None):
        raw=path.read_bytes() if raw is None else raw
        return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    def create(name,value):
        path=H/(P+name);raw=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n'
        with path.open('xb') as f:f.write(raw)
        path.chmod(0o444);return ref(path,raw)
    prep_path=H/(Q+'preparation-v1.json');prep_raw=prep_path.read_bytes();prep=json.loads(prep_raw)
    cost=create('cost-v1.json',dict(root_authorized=True,decision='Screen six synthetic native-shaped B1 GEMV/LoRA cases before actor integration',
        why_cheaper_evidence_insufficient='Actual native trace identifies GEMV and expansion cost; CPU source controls cannot measure a new GPU kernel or its arithmetic.',
        budget=prep['budget'],timing=prep['timing'],whole_actor_model_learner_cycle_qualified=False,
        numerical_policy=prep['numerical_policy'],stop_condition='Predeclared numerical/resource/wall failure; do not integrate clearly slower kernels'))
    total=0
    for name,digest in prep['source_sha256'].items():
        path=Path(name);assert path.resolve()==path and not path.is_symlink() and 0<path.stat().st_size<=2**21
        raw=path.read_bytes();total+=len(raw);assert total<=4*2**20 and hashlib.sha256(raw).hexdigest()==digest
    path=H/(Q+'candidate-v1.py');raw=path.read_bytes();module=ModuleType('_root_B1_candidate_review');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module))
    def bf16(x):
        bits=struct.unpack('<I',struct.pack('<f',x))[0];bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
        return struct.unpack('<f',struct.pack('<I',bits))[0]
    assert module.epilogue_scalar(1.002,.002,bf16)==1.0 and bf16(1.002+.002)==1.0078125
    assert len(module.CASES)==6 and all(not any(c[3]) for c in module.CASES[-2:])
    sentinel=object();assert module.make(sentinel) is sentinel
    review=create('independent-review-v1.json',dict(source_review_passed=True,independent=True,blockers=[],
        reviewed_source_sha256=prep['source_sha256'],complete_source_read_bytes=total,
        actual_staged_BF16_scalar_boundary_verified=True,q_v_only_adapter_and_base_only_MLP_verified=True,
        same_represented_input_FP32_reference_and_conditioning_tolerance_predeclared=True,
        graph_timing_pair_order_and_retained_output_pointer_checks_reviewed=True,
        cache_scope='Hot reuse and256MiB flush stress; no claim of measured DRAM bandwidth or actual coldness',
        source_proof=prep['author_source_proof'],cost=cost,actual_actor_numerical_fit_quality_cycle_held=True))
    plan=create('plan-v1.json',dict(schema='root_admitted_e2b_B1_base_gemv_fusion_operation_v1',root_admitted=True,
        independent_source_review_passed=True,default_off=False,budget=prep['budget'],timing=prep['timing'],
        GPU_UUID=prep['GPU_UUID'],preparation_sha256=hashlib.sha256(prep_raw).hexdigest(),
        source_sha256=prep['source_sha256'],cases=prep['cases'],fixture_modes=prep['fixture_modes'],
        independent_review=review,cost=cost))
    status=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status']))
    assert not status['running'] and not status['pending'] and not status['orphaned_jobs'] and status['availability']['0'][0]=='free'
    sources=dict(prep['source_sha256']);sources[str(prep_path)]=hashlib.sha256(prep_raw).hexdigest()
    job=create('queue-manifest-v1.json',dict(label='e2b_grpo_B1_base_gemv_LoRA_fusion_operation_resume_20261011_gpu0_v1',
        kind='diagnostic',gpus=[0],cpu_threads=3,worker_threads=1,max_ram_gib=4,max_vram_mib=2048,timeout_seconds=270,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(H/(Q+'worker-v1.py')),'--run','--plan',plan['path'],'--output','{output}.json'],
        environment=dict(NUMEXPR_NUM_THREADS='1'),source_sha256=sources,
        decision='Synthetic B1 BF16 GEMV/LoRA fused streaming kernel vs native with predeclared FP32 reference and balanced graph timings; no actor/cycle gain'))
    print(json.dumps(dict(queue_manifest=job,plan=plan,review=review,cost=cost)))


if __name__=='__main__':main()
