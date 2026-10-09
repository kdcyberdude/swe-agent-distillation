"""Metadata-only exact actual native-frame CPU audit packet."""
import os
from pathlib import Path
import resource
import sys
import time
import json

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
STEM='e2b_global_triangular_qk_vjp_';READER=HERE/(STEM+'readout_resume_20261008_v1.py')
PREP=HERE/(STEM+'readout_preparation_resume_20261008_v1.json');MF=HERE/(STEM+'readout_manifest_preparation_resume_20261008_v1.json')
PROOF=HERE/(STEM+'readout_source_proof_resume_20261008_v1.json');AP=HERE/(STEM+'readout_admitted_plan_resume_20261008_v1.json')
OUTPUT=HERE/(STEM+'independent_readout_result_resume_20261008_v1.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


def main():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'EmptyCUDA/sourceCPU44 required')
    require(all(not p.exists() for p in (PREP,MF,PROOF)),'New immutable CPU outputs required')
    operations=[];sources={str(READER):sha(READER),str(Path(__file__).resolve()):sha(__file__)}
    for index in (1,4):
        prep=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v1.json');ap=HERE/(STEM+f'admitted_plan_gpu{index}_resume_20261008_v1.json');mf=HERE/(STEM+f'manifest_gpu{index}_resume_20261008_v1.json')
        job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_whole_VJP_resume_20261008_gpu{index}_v1';r=read(job/'worker/whole-vjp-result.json')
        require(read(job/'receipt.json')['exit_code']==0 and r['completed'] is True and r['full_frame_bytes_exact_diagnostic']==dict(Y=True,gQ=True,gK=True,gV=True),'Actual same-input complete native frame required')
        operations.append(dict(preparation=ref(prep),admitted_plan=ref(ap),manifest=ref(mf),job=str(job),result=ref(job/'worker/whole-vjp-result.json')))
        sources.update(read(ap)['source_sha256'])
        for p in (prep,ap,mf,job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/whole-vjp-result.json',job/'worker/fixture-qualification.json'):sources[str(p)]=sha(p)
    audit=HERE/'e2b_global_triangular_qk_independent_readout_result_resume_20261008_v1.json'
    proof=dict(status='SOURCE_METADATA_ONLY_ACTUAL_TWO_ARCH_NATIVE_FRAME_CPU_PACKET_READY',reported_architectures=[[12,0],[8,9]],
        prospective_saved_output_bytes=sum(x['bytes'] for op in operations for x in read(op['result']['path'])['retained_arrays']),
        saved_F64_references_reread_or_recomputed=False,operation_and_model_payload_read_or_hashed=False,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    write(PROOF,proof);sources[str(PROOF)]=sha(PROOF)
    prep=dict(schema='e2b_global_triangular_QK_native_frame_CPU_preparation_v1',default_off=True,dispatch_admitted=False,reader=str(READER),reader_sha256=sha(READER),
        hold_reason='Root bounded actual source/archive/native-frame output byte admission; no numerical reference/GEMM repetition',qualified_QK_audit=ref(audit),operations=operations,
        proposed_CPU_output=str(OUTPUT),resources=dict(CPU=1,math_threads=1,AS_GiB=1,RSS_MiB=300,RAM_GiB=1,inner_seconds=120,queue_seconds=150),source_sha256=sources)
    write(PREP,prep)
    manifest=dict(label='e2b_global_triangular_QK_native_frame_independent_CPU_resume_20261008_v1',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=1,timeout_seconds=150,
        environment={},default_off=True,dispatch_allowed=False,diagnostic_timing=True,hold_reason=prep['hold_reason'],decision='Audit both real-closed native-graph wholeattention diagnostics source/argv/caps and all saved Y/gQ/sharedK/sharedV BF16 outputs; no F64 reference rehash/recompute or real-candidate promotion.',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(AP),'--output',str(OUTPUT)],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,manifest)
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'No framework imported')
    print(json.dumps(dict(preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),CPU_seconds=time.monotonic()-began,prospective_archive_bytes=sum(Path(p).stat().st_size for p in manifest['source_sha256']))))


if __name__=='__main__':main()
