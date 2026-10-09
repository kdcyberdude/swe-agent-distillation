"""Prospective current-QK SFT2 CPU source proof and exact metadata binder."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
STEM='e2b-global-triangular-qk-current-sft2-readout-resume-20261008'
READER=HERE/'e2b_global_triangular_qk_current_sft_readout_resume_20261008_v1.py'
PREP=HERE/(STEM+'-preparation-v1.json');PROOF=HERE/(STEM+'-source-proof-v1.json')
GPU_STEM='e2b-global-triangular-qk-current-sft2-resume-20261008'


def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def prepare():
    began=time.monotonic();require(not PREP.exists() and not PROOF.exists(),'New prospective CPU metadata required')
    import e2b_global_triangular_qk_current_sft_readout_resume_20261008_v1 as reader
    helpers=reader.prepare_helpers();require(len(helpers)==6 and all(v['inverse_exact'] for v in reader.DERIVATIONS.values()),'All original source-derived objective/state/cache/trajectory count inverses required')
    sources={str(READER):sha(READER),str(Path(__file__).resolve()):sha(__file__)};gpu_preps={};reported_archive={}
    for arm in ('native','triangle'):
        path=HERE/(GPU_STEM+f'-{arm}-preparation-v1.json');mf=HERE/(GPU_STEM+f'-{arm}-manifest-preparation-v1.json');p=read(path)
        gpu_preps[arm]=ref(path);sources.update(p['source_sha256']);sources[str(path)]=sha(path);sources[str(mf)]=sha(mf)
        reported_archive[arm]=sum(Path(k).stat().st_size for k in read(mf)['source_sha256'])
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if isinstance(path,str):
            p=Path(path).resolve()
            if p.is_relative_to(HERE.parent) and p.is_file():sources[str(p)]=sha(p)
    proof=dict(status='SOURCE_ONLY_CURRENT_SFT2_CPU_READY',reader=ref(READER),original_source_count_derivations=reader.DERIVATIONS,
        protected_original_gates='Full changing-batch masked objective, original warmup/reset/continuousAdamW,18rank rows/full100 gradients,100 exported LoRA/6×400Adam2 tensors/update1 gradients, compact/norm/pointer/softmax/AV-SAC architecture/layout/count/cap/source/restoration checks retained.',
        new_current_QK_gates='All6rank×42call witnesses, all8 actual score exact/native oracle+positive futurezero, finitebounded domain/canonicalmask/current geometry/source closure/native backward21calls, PTX+cubin and current original attention restore.',
        qualification='Current byte-preservation/native-equivalent state diagnostics only. Original fixed F64 gates independent; native accuracy on new current inputs is unassessed. No48 quality or training-speed promotion.',
        actual_operations_bound=False,source_framework_array_model_trace_calls=0,prospective_GPU_archive_bytes=reported_archive,
        resources=dict(CPU=1,math_threads=1,RAM_GiB=2,AS_GiB=2,inner_seconds=120,queue_seconds=150),CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(PROOF,proof);sources[str(PROOF)]=sha(PROOF)
    prep=dict(schema='e2b_current_QK_SFT2_prospective_independent_CPU_v1',default_off=True,dispatch_admitted=False,reader=str(READER),reader_sha256=sha(READER),source_sha256=sources,operations=None,GPU_preparations=gpu_preps,
        proposed_CPU_output=str(HERE/(STEM+'-result-v1.json')),resources=proof['resources'],hold_reason='Actual closed non-overlapping native+triangle GPU pair must be bound and independently root-admitted before CPU payload/archive readout.')
    write(PREP,prep);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'No framework in source proof')
    return dict(status='PROSPECTIVE_CPU_READY',preparation=ref(PREP),proof=ref(PROOF),sourcepins=len(sources),GPU_archive_bytes=reported_archive)


def bind():
    base=read(PREP);draft=copy.deepcopy(base);draft['operations']={};sources=dict(base['source_sha256']);sources[str(PREP)]=sha(PREP)
    for arm in ('native','triangle'):
        ap=HERE/(GPU_STEM+f'-{arm}-admitted-plan-v1.json');mf=HERE/(GPU_STEM+f'-{arm}-manifest-v1.json');job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_current_SFT2_{arm}_resume_20261008_v1'
        require(read(job/'job.json')==read(mf) and sha(job/'job.json')==read(job/'launch.json')['job_sha256'] and read(job/'receipt.json')['label']==job.name
            and read(job/'receipt.json')['reason']=='completed' and read(job/'receipt.json')['exit_code']==0 and not read(job/'receipt.json')['timed_out'],'Exact actual closed successful pair metadata required')
        draft['operations'][arm]=dict(preparation=base['GPU_preparations'][arm],admitted_plan=ref(ap),manifest=ref(mf),job=str(job))
        sources.update(read(ap)['source_sha256'])
        for path in (ap,mf,job/'job.json',job/'launch.json',job/'receipt.json'):sources[str(path)]=sha(path)
    draft.update(source_sha256=sources,hold_reason='HELD actual closed current-QK SFT2 pair for independent root CPU resource/source admission')
    path=HERE/(STEM+'-actual-input-draft-v1.json');write(path,draft)
    manifest=dict(label='e2b_global_triangular_QK_current_SFT2_independent_CPU_resume_20261008_v1',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,timeout_seconds=150,environment={},default_off=True,dispatch_allowed=False,diagnostic_timing=True,hold_reason=draft['hold_reason'],decision='Independently audit current full-six two-update source/ABI/domain/call/AV-cache/exact gradient/state preservation. Original F64 accuracy remains separate; diagnostic oracle loop timing does not promote full training speed.',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(HERE/(STEM+'-admitted-plan-v1.json')),'--output',draft['proposed_CPU_output']],source_sha256={**sources,str(path):sha(path)})
    mf=HERE/(STEM+'-manifest-preparation-v1.json');write(mf,manifest)
    return dict(status='HELD_ACTUAL_METADATA_BOUND',preparation=ref(path),manifest=ref(mf))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--bind',action='store_true');args=parser.parse_args()
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Exact sourceCPU44/emptyCUDA required');resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    require(args.prepare!=args.bind,'Exactly source prepare or actual metadata bind required');print(json.dumps(prepare() if args.prepare else bind()))
