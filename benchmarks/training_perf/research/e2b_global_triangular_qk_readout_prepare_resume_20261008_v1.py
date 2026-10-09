"""Source/metadata-only actual triangular QK independent CPU packet."""
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
STEM='e2b_global_triangular_qk_'
GPU_PREP=HERE/(STEM+'preparation_resume_20261008_v2.json');GPU_AP=HERE/(STEM+'admitted_plan_resume_20261008_v2.json');GPU_MF=HERE/(STEM+'manifest_resume_20261008_v2.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_retained_operation_resume_20261008_gpu1_v2'
READER=HERE/(STEM+'readout_resume_20261008_v1.py');PREP=HERE/(STEM+'readout_preparation_resume_20261008_v1.json')
MF=HERE/(STEM+'readout_manifest_preparation_resume_20261008_v1.json');PROOF=HERE/(STEM+'readout_source_proof_resume_20261008_v1.json')
AP=HERE/(STEM+'readout_admitted_plan_resume_20261008_v1.json');OUTPUT=HERE/(STEM+'independent_readout_result_resume_20261008_v1.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


def prepare():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'Source-only emptyCUDA CPU44 required')
    require(all(not p.exists() for p in (PREP,MF,PROOF)),'New immutable outputs required')
    actual=read(GPU_AP);runtime=read(JOB/'worker/operation-result.json');receipt=read(JOB/'receipt.json');mf=read(GPU_MF)
    require(receipt['exit_code']==0 and runtime['completed'] and runtime['error'] is None
        and [c['head'] for c in runtime['cases']]==list(range(8)) and runtime['full8_numerical_coverage'] is True,'Exact actual completed all8 operation required')
    proof=dict(status='SOURCE_METADATA_ONLY_ACTUAL_TRIANGULAR_QK_CPU_PACKET_READY',actual_receipt=ref(JOB/'receipt.json'),
        actual_operation_result=ref(JOB/'worker/operation-result.json'),reported_all8_strict_pass=runtime['numerical_status']=='ALL8_CANDIDATE_ACTIVE_QK_STRICT_PASS',
        independent_arrays_or_numeric_qualification=False,new_FP64_GEMM_count=0,
        planned_hash_stream_bytes=sum(x['bytes'] for x in runtime['retained_arrays'])+runtime['fixture']['immutable_stat'][2],
        planned_scope='Independently hash source archives/fixture/saved outputs/refs, recompute unchanged strict all8 active metrics from existing F64 arrays, verify active byte equality as diagnostic and every future positive-zero byte.',
        CPU=dict(affinity=[44],seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20),
        payload_arrays_read_or_hashed=False)
    write(PROOF,proof)
    links={name:ref(path) for name,path in [('preparation',GPU_PREP),('admitted_plan',GPU_AP),('manifest',GPU_MF),
        ('operation_result',JOB/'worker/operation-result.json'),('fixture_qualification',JOB/'worker/fixture-qualification.json')]}
    sources={**actual['source_sha256'],str(READER):sha(READER),str(Path(__file__).resolve()):sha(__file__),str(PROOF):sha(PROOF)}
    for path in [GPU_PREP,GPU_AP,GPU_MF,JOB/'job.json',JOB/'launch.json',JOB/'receipt.json',JOB/'worker/operation-result.json',JOB/'worker/fixture-qualification.json']:sources[str(path)]=sha(path)
    prep=dict(schema='e2b_global_triangular_QK_CPU_preparation_v1',default_off=True,dispatch_admitted=False,
        hold_reason='Root admits bounded independent saved-reference/source readout; no GPU or new F64 GEMM',
        reader=str(READER),reader_sha256=sha(READER),expected_job_label=JOB.name,operation={**links,'job':str(JOB)},
        resources=dict(CPU=1,math_threads=1,RAM_GiB=2,AS_GiB=2,reader_seconds=120,queue_seconds=150),
        proposed_CPU_output=str(OUTPUT),source_sha256=sources)
    write(PREP,prep)
    cpu_mf=dict(label='e2b_global_triangular_QK_independent_CPU_resume_20261008_v1',kind='diagnostic',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,
        timeout_seconds=150,environment={},diagnostic_timing=True,default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        decision='Independently recompute unchanged original strict QK metrics on full all8 saved F64 refs; verify archived source/caps/fixtures/compiled binary and active/future BF16 outputs. No new reference GEMMs.',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(AP),'--output',str(OUTPUT)],
        source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,cpu_mf)
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source prep imported framework')
    print(json.dumps(dict(preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),CPU_seconds=time.monotonic()-began,
        prospective_archive_bytes=sum(Path(p).stat().st_size for p in cpu_mf['source_sha256']),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':prepare()
