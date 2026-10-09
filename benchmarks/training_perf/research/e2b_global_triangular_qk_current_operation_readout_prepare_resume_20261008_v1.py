"""Actual-C0 metadata binding for independent current-head0 QK CPU assessment."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
BASE='e2b_global_triangular_qk_current_operation_'
READER=HERE/(BASE+'readout_resume_20261008_v1.py')
PREP=HERE/(BASE+'readout_preparation_resume_20261008_v1.json')
MF=HERE/(BASE+'readout_manifest_preparation_resume_20261008_v1.json')
PROOF=HERE/(BASE+'readout_source_proof_resume_20261008_v1.json')
GUIDE=HERE/(BASE+'readout_root_admission_guide_resume_20261008_v1.json')
AP=HERE/(BASE+'readout_admitted_plan_resume_20261008_v1.json')
OUTPUT=HERE/(BASE+'independent_readout_result_resume_20261008_v1.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_current_operation_resume_20261008_gpu1_v1'


def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(path):return dict(path=str(path),sha256=sha(path))
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def prepare():
    start=time.monotonic();require(os.sched_getaffinity(0)=={47} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Source-only CPU47/emptyCUDA required')
    require(not any(p.exists() for p in (PREP,MF,PROOF,GUIDE,OUTPUT)),'Fresh CPU held paths required')
    gp=HERE/(BASE+'preparation_resume_20261008_v1.json');ga=HERE/(BASE+'admitted_plan_resume_20261008_v1.json');gm=HERE/(BASE+'manifest_resume_20261008_v1.json')
    prep,ap,mf=map(read,(gp,ga,gm));receipt=read(JOB/'receipt.json');launch=read(JOB/'launch.json')
    require(sha(ga)=='0ec814ea2f61df6b659fb384e40b83d95fbd2d0ea090dfee17c2d90ce2d98a05' and sha(gm)=='c781881ee1ff76e99c66abfe84d1486b0bfb62da1daeb6e928984606ec7d4d3a'
        and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and read(JOB/'job.json')==mf
        and mf['source_sha256']==launch['source_sha256']=={**ap['source_sha256'],str(ga):sha(ga)},'Exact actual C0 queue metadata binding required')
    result_path=JOB/'worker/current-operation-result.json';fixture_path=JOB/'worker/fixture-qualification.json';r=read(result_path)
    require(r['completed'] and r['error'] is None and r['plan_sha256']==sha(ga) and r['worker_sha256']==ap['worker_sha256'] and r['strict_policy']==prep['numerical_policy'] and r['new_F64_GEMMs']==1 and len(r['retained_arrays'])==2,'Actual source-bound head0 result metadata required')
    raw=READER.read_text();compile(raw,str(READER),'exec');tree=ast.parse(raw)
    forbidden={'torch','triton','safetensors'}
    require(not any((isinstance(n,ast.Import) and any(x.name.split('.')[0] in forbidden for x in n.names)) or (isinstance(n,ast.ImportFrom) and n.module and n.module.split('.')[0] in forbidden) for n in ast.walk(tree)),'CPU reader imports GPU framework')
    require(raw.count('summarize(ref,bits)')==1 and prep['numerical_policy']['heads']==[0]
        and 'reference_reused=True' in raw and 'set(retained)=={\'native\',\'candidate\'}' in raw and 'head0_candidate_future_positive_zero_failures' in raw,'Same unchanged metric/reference/two actual head outputs required')
    proof=dict(status='HELD_ACTUAL_CURRENT_HEAD0_CPU_SOURCE_AND_METADATA_BINDING_PASS',actual_GPU_preparation=link(gp),actual_GPU_admission=link(ga),actual_GPU_manifest=link(gm),actual_GPU_receipt=link(JOB/'receipt.json'),actual_result=link(result_path),
        numerical_policy=prep['numerical_policy'],candidate_head0_gpu_reported_pass=r['numerical_status'],reported_pass_is_not_independent_CPU_qualification=True,
        original_metric_source_unchanged=True,same_captured_represented_inputs_and_FP64_reference_reused=True,fresh_reference_GEMMs=0,
        independent_gates='Full source/archive/queue/resources/flags closure; hash exact current fixture, saved full head0 F64/ref/output/compiled binaries once; recompute captured and replayed native+candidate strict active metrics, all rows/outliers/distributions; head0 future positivezero separately. Native failure and bit differences remain diagnostics.',
        scope='Current earliest warmup rank1/T7437/head0 arithmetic only. All8 numerical accuracy, incoming-gradient/attentionVJP and fulltraining remain unqualified.',
        resource=dict(cpu_threads=1,math_threads=1,max_RAM_GiB=2,AS_bytes=2*2**30,worker_seconds=120,queue_seconds=150),
        metadata_only_preparation=True,array_or_archive_payload_bytes_hashed=0,framework_imports=0,GPU_calls=0,queue_calls=0,
        CPU=dict(core=47,seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    write(PROOF,proof);sources=dict(ap['source_sha256'])
    for p in (READER,Path(__file__).resolve(),PROOF,gp,ga,gm,result_path,fixture_path,JOB/'receipt.json',JOB/'launch.json',JOB/'job.json'):sources[str(p)]=sha(p)
    bound=dict(schema='e2b_global_triangular_QK_current_CPU_preparation_v1',default_off=True,dispatch_admitted=False,hold_reason='Root actual independent CPU admission required',preparation=str(PREP),reader=str(READER),reader_sha256=sha(READER),expected_job_label=JOB.name,
        operation=dict(job=str(JOB),preparation=link(gp),admitted_plan=link(ga),manifest=link(gm),operation_result=link(result_path),fixture_qualification=link(fixture_path)),numerical_policy=prep['numerical_policy'],resource=proof['resource'],source_sha256=sources,proposed_CPU_output=str(OUTPUT),automatic_promotion=False)
    write(PREP,bound)
    held=dict(label='e2b_global_triangular_QK_current_head0_independent_CPU_resume_20261008_v1',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,timeout_seconds=150,max_gpu_memory_mib={},environment={},diagnostic_timing=True,dispatch_allowed=False,hold_reason=bound['hold_reason'],automatic_promotion=False,
        decision='Independently qualify retained current head0 scores against the unchanged saved FP64 reference before any further current-SFT diagnostic; no reference recomputation.',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(AP),'--output',str(OUTPUT)],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,held)
    guide=dict(status='HELD_ROOT_CPU_ADMISSION_REQUIRED',preparation=link(PREP),manifest=link(MF),proof=link(PROOF),proposed_AP=str(AP),proposed_output=str(OUTPUT),output_parent_already_exists=OUTPUT.parent.is_dir(),
        source_formula='AP.source_sha256 = prepared sources + prep/MF/rootreview path/SHA pins; add root_source_admission path/SHA. AP never selfpins. Actual CPU MF.source_sha256 = final AP sources + AP path/SHA.',
        protected_changes='Only default_off=False, dispatch_admitted=True, hold_reason=None, expanded source_sha256 and one added root_source_admission field. Actual MF kind must cpu/gpus=[] and dispatch_allowed=True.',
        source_count=len(held['source_sha256']),prospective_archive_bytes=sum(Path(p).stat().st_size for p in held['source_sha256']),payload_bytes_read_or_hashed=0,queue_or_GPU_dispatch=False)
    write(GUIDE,guide);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(preparation=link(PREP),manifest=link(MF),proof=link(PROOF),guide=link(GUIDE),source_count=guide['source_count'],prospective_archive_bytes=guide['prospective_archive_bytes'],CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':prepare()
