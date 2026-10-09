"""Source-only held screen for the earliest actual current-SFT QK difference."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
STEM='e2b_global_triangular_qk_current_operation_'
WORKER=HERE/(STEM+'resume_20261008_v1.py')
PREP=HERE/(STEM+'preparation_resume_20261008_v1.json')
MF=HERE/(STEM+'manifest_preparation_resume_20261008_v1.json')
PROOF=HERE/(STEM+'source_proof_resume_20261008_v1.json')
GUIDE=HERE/(STEM+'root_admission_guide_resume_20261008_v1.json')
AP=HERE/(STEM+'admitted_plan_resume_20261008_v1.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_current_SFT2_native_resume_20261008_v1'


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(path):return dict(path=str(path),sha256=sha(path))
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def prepare():
    started=time.monotonic();require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Source-only CPU44/emptyCUDA required')
    require(not any(p.exists() for p in (PREP,MF,PROOF,GUIDE)),'Fresh held output files required')
    old_path=HERE/'e2b_global_triangular_qk_preparation_resume_20261008_v2.json';old=read(old_path)
    current_path=HERE/'e2b-global-triangular-qk-current-sft2-resume-20261008-native-preparation-v1.json';current=read(current_path)
    capture_ap=HERE/'e2b-global-triangular-qk-current-sft2-resume-20261008-native-admitted-plan-v1.json'
    capture_mf=HERE/'e2b-global-triangular-qk-current-sft2-resume-20261008-native-manifest-v1.json'
    witness_path=JOB/'worker/global-QK-current-runtime-rank1.json';witness=read(witness_path);record=witness['records'][0];first=witness['state']['first_difference']
    require(sha(capture_ap)=='d991ad2965e826fa24455e58ad332d3a13a92b177052213c9a451dad6a91af30' and witness['plan_sha256']==sha(capture_ap)
        and read(JOB/'receipt.json')['exit_code']==1 and read(JOB/'job.json')==read(capture_mf),'Actual earliest native first-failure admission required')
    require(witness['rank']==1 and witness['qk_arm']=='native' and not witness['completed'] and len(witness['records'])==1 and first['head']==0 and first['ordinal']==record['ordinal']==0 and record['tokens']==7437
        and witness['original_attention_restored'] and witness['source_inverse_exact'] and witness['current_training_provenance'] and first['native_not_an_accuracy_reference'],'Exact current first-local difference required')
    path=Path(first['path']);st=path.stat();stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    require(stat==[66308,68828154,400393646,1791514729977519150],'Frozen actual earliest fixture stat required')
    with path.open('rb') as f:n=struct.unpack('<Q',f.read(8))[0];require(0<n<=65536,'Bounded header');raw=f.read(n)
    header=json.loads(raw);N=7437;expected_shapes=dict(candidate_head=[N,N],mask=[1,1,N,N],native_head=[N,N],query=[1,8,N,512],shared_key=[N,512])
    require(set(header)==set(expected_shapes) and hashlib.sha256(raw).hexdigest()=='3d2c3db9c956f418a9f81f9d1547dc8e4ea29d944915c18a665ec413784cbdf8','Exact small actual header required')
    end=0
    for name,item in sorted(header.items(),key=lambda row:row[1]['data_offsets'][0]):
        begin,stop=item['data_offsets'];require(item['dtype']=='BF16' and item['shape']==expected_shapes[name] and begin==end and stop-begin==2*math.prod(item['shape']),'Complete BF16 represented operand/output layout required');end=stop
    require(8+n+end==st.st_size and record['query']==dict(shape=[1,8,N,512],stride=[N*4096,512,4096,1],dtype='torch.bfloat16')
        and record['key']==dict(shape=[1,8,N,512],stride=[0,0,512,1],dtype='torch.bfloat16') and record['scale']==1. and record['recompute'] and record['finite_bounded_QK'] and record['mask_canonical'],'Actual current layout/scalar/finite-domain evidence required')
    raw_worker=WORKER.read_text();compile(raw_worker,str(WORKER),'exec');tree=ast.parse(raw_worker)
    require(raw_worker.count('fixture_sha=sha(path)')==1 and 'torch.as_strided(key,(1,8,N,512),tuple(record[\'key\'][\'stride\']))' in raw_worker
        and raw_worker.count('q[0,0].double()@key.double().T')==1 and 'captured_replayed_BF16_exact_diagnostic' in raw_worker and 'original.owned_sources(plan)' in raw_worker,'Single fresh same-input fullreference/exact-stride/source-closure/diagnostic seams required')
    policy={k:old['policy'][k] for k in ('coordinate_BF16_ULP','coordinate_full_raw_QK_RMS_allowance','each_active_row_error_norm_over_reference_norm','exact_zero_row_budget','QK_bound')}
    require(policy==dict(coordinate_BF16_ULP=1.5,coordinate_full_raw_QK_RMS_allowance=1e-6,each_active_row_error_norm_over_reference_norm=.0045,exact_zero_row_budget=0.,QK_bound=65536.),'Original prospectively fixed budgets changed')
    policy.update(heads=[0],reference_domain='Complete raw-QK head0 F64 RMS; all lower/diagonal coordinates and EACH active row checked; future zeros checked separately.',native_reference_failures_are_diagnostic=True,exact_native_bits_are_not_accuracy_gate=True)
    proof=dict(status='HELD_CURRENT_QK_EARLIEST_CAPTURE_SOURCE_AND_GEOMETRY_PROOF_PASS',capture_admission=link(capture_ap),capture_manifest=link(capture_mf),capture_witness=link(witness_path),
        captured_stat=stat,header_sha256=hashlib.sha256(raw).hexdigest(),payload_bytes_read_or_hashed=0,small_header_bytes_read=8+n,
        actual_current_training_inputs=True,first_head=0,ordinal=0,tokens=N,all8_queries_real_no_synthetic_heads=True,shared_key_zero_strides_reconstructed=True,
        same_represented_full_D512_F64_reference_GEMMs=1,old_T7436_reference_reuse=False,original_budgets=policy,
        native_and_candidate_captured_and_replayed_compared_separately=True,byte_replay_is_diagnostic=True,
        score_only_scope='Head0 at current native-arm warmup first-local arithmetic difference; no actual represented incoming dScore captured. No fullattention/backward or training qualification.',
        source_contract='Frozen triangular kernel and frozen original active metric sources unchanged; canonical finite-min mask and bounded finite Q/K revalidated at runtime before omitted future arithmetic. Full8 output allocation/zero stores included in timing.',
        decision='Determine which retained actual head0 score arms meet unchanged F64 gates before any further fullmodel diagnostic. Keep all errors/distributions/outliers and one reusable F64 reference; no model/optimizer or repeated quality evaluation.',
        cost=dict(GPU=1,CPU=1,math=1,RAM_GiB=16,GPU_MiB=12288,worker_seconds=180,queue_seconds=210,retained_bytes=2**30,reference_bytes=8*N*N+128,timing_warmups=2,timing_repeats=3),
        CPU=dict(core=44,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20,seconds=time.monotonic()-started),framework_imports=0,GPU_calls=0,queue_calls=0)
    write(PROOF,proof)
    sources=dict(old['source_sha256'])
    for p,h in current['source_sha256'].items():require(p not in sources or sources[p]==h,'Conflicting frozen source pins:'+p);sources[p]=h
    for p in (WORKER,Path(__file__).resolve(),old_path,current_path,PROOF,capture_ap,capture_mf,witness_path,JOB/'receipt.json',JOB/'launch.json',JOB/'job.json'):sources[str(p)]=sha(p)
    prep=dict(schema='e2b_global_triangular_QK_current_operation_preparation_v1',default_off=True,dispatch_allowed=False,hold_reason='Root current-input numerical-screen admission and leased G1 resources required',preparation=str(PREP),worker=str(WORKER),worker_sha256=sha(WORKER),UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
        capture=dict(job=str(JOB),admitted_plan=link(capture_ap),manifest=link(capture_mf),witness=link(witness_path)),fixture=dict(path=str(path),stat=stat,header=header,header_sha256=hashlib.sha256(raw).hexdigest(),payload_sha256='UNASSESSED_RUNTIME_SINGLE_FULL_HASH_REQUIRED'),actual_call=record,numerical_policy=policy,vendor_versions=old['vendor_versions'],
        resource=proof['cost'],source_sha256=sources,automatic_promotion=False,current_training_recipe_qualified=False,full_attention_VJP_qualified=False,cost_decision=proof['decision'])
    write(PREP,prep)
    mf=dict(label='e2b_global_triangular_QK_current_operation_resume_20261008_gpu1_v1',kind='diagnostic',gpus=[1],cpu_threads=1,worker_threads=1,max_ram_gib=16,timeout_seconds=210,max_gpu_memory_mib={'1':12288},environment={},diagnostic_timing=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],automatic_promotion=False,decision=prep['cost_decision'],command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(AP),'--output','{output}'],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,mf)
    guide=dict(status='HELD_ROOT_ADMISSION_REQUIRED',preparation=link(PREP),manifest=link(MF),proof=link(PROOF),proposed_AP=str(AP),
        source_formula='AP.source_sha256 = prepared sources + prep path/SHA + held MF path/SHA + root review path/SHA; add root_source_admission path/SHA. AP never selfpins. Actual MF.source_sha256 = final AP sources + AP path/SHA.',
        protected_changes='Only default_off=False, dispatch_allowed=True, hold_reason=None, expanded source_sha256 and one added root_source_admission field. All original numerical/capture/math/resource fields remain exact.',
        source_count=len(mf['source_sha256']),prospective_archive_bytes=sum(Path(p).stat().st_size for p in mf['source_sha256']),fixture_archived=False,
        future_CPU_readout='Independent CPU kind=cpu/gpus=[]/onecore/math1/RAM2GiB/AS2GiB/120inner150queue may reuse the single retained FP64 reference and replay BF16 outputs. Captured score streams can be read from the pinned actual fixture. No reference GEMM repeated.',queue_or_GPU_dispatch=False)
    write(GUIDE,guide);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(preparation=link(PREP),manifest=link(MF),proof=link(PROOF),guide=link(GUIDE),source_count=guide['source_count'],prospective_archive_bytes=guide['prospective_archive_bytes'],CPU_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':prepare()
