"""Prepare HELD actual13187 memory packet; materialize v2 only after actual operation PASS."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import e2b_query_tiled_windowed_fp64_fullmodel_memory_resume_20261008 as w

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
STEM='e2b-query-tiled-windowed-fp64-fullmodel-memory-resume-20261008-'
CSTEM='e2b-query-tiled-windowed-fp64-fullmodel-memory-readout-resume-20261008-'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def link(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    if path.exists():assert read(path)==value,'Retained packet differs';return
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def prepare(qualify):
    worker=Path(w.__file__).resolve()
    reader=HERE/'e2b_query_tiled_windowed_fp64_fullmodel_memory_readout_resume_20261008.py'
    proofsource=HERE/'e2b_query_tiled_windowed_fp64_fullmodel_memory_CPU_proof_resume_20261008.py'
    proof=HERE/(STEM+'CPU-proof-v1.json')
    p=read(proof)
    assert p['status']=='PASS' and p['checks_count']==35 and p['worker_sha256']==sha(worker)
    assert p['reader_sha256']==sha(reader) and p['kernel_sha256']==sha(w.KERNEL) and p['proof_source_sha256']==sha(proofsource)
    oldprep=HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-preparation-v1.json'
    oldqualified=HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-root-readout-result-v1.json'
    assert sha(oldqualified)=='c15662f90fdb99dbef3c7a0ce2920b669b0933b27333175e6357d5aba539b2e3'
    old=read(oldprep);opprep=HERE/'e2b-query-tiled-attention-windowed-fp64-resume-20261008-preparation-v1.json'
    op=read(opprep)
    assert op['default_off'] is True and op['dispatch_allowed'] is False
    required={'result_path':str(w.QUALIFIED_RESULT),'reader_path':str(w.READER),'reader_sha256':sha(w.READER),
      'worker_path':str(w.operation.WORKER),'worker_sha256':sha(w.operation.WORKER),'kernel_sha256':sha(w.KERNEL),
      'status':'RETAINED_CASES_WINDOWED_F64_TILED_ACCURACY_CONTROL_PASS',
      'all_original_generated_operation_accuracy_gates_pass':True}
    # Conservative attention contractions: FWD, outer replay, inner tile replay and ideal VJP.
    n=13187
    local_pairs=sum((min(s+512,n)-s)*(min(s+512,n)-max(0,s-511)) for s in range(0,n,512))
    global_pairs=n*n
    work={'tokens':n,'local_layers':28,'global_layers':7,'local_query_key_pairs_per_layer':local_pairs,
      'global_query_key_pairs_per_layer':global_pairs,
      'conservative_attention_F64_FLOPs':20*8*(28*256*local_pairs+7*512*global_pairs),
      'old_full_key_same_accounting_FLOPs':20*8*(28*256+7*512)*global_pairs,
      'factor20_scope':'4 H*D*pairs forward +4 outer checkpoint replay +4 inner tile replay +8 ideal QK/AV backward; algorithmic conservative accounting, not a measured CUDA instruction count.',
      'exclusions':'Model loading/native body/LoRA/FP32 head/mask-domain reductions/allocator/launch work not counted; no guaranteed170s success or hardware saturation claim.'}
    contract=HERE/(STEM+'source-contract-v1.json')
    write(contract,{'schema':'e2b_windowed_fp64_fullmodel_memory_source_contract_v1',
      'original_worker':link(w.original.__file__),'original_independent_reader':link(HERE/'e2b_query_tiled_fullmodel_memory_readout_resume_20261008.py'),
      'new_worker':link(worker),'new_reader':link(reader),'qualified_original_F32_memory_readout':link(oldqualified),
      'required_new_operation_qualification':required,'CPU_source_proof':link(proof),
      'worker_changes':'Original earned13187 full IDs/masks/adapter/native model100trainables/chunk128 selected432score unit VJP/residency reserve/ownership/gates/finally restore untouched. Only kernel route, exact earned generated-case qualifier before framework, explicit170/180 lifetime and new source/schema/output metadata.',
      'reader_changes':'Original closed resource/sourcearchive/header/record/100finiteVJP/70layer/allocator/boardcap/cleanup/scope checks retained. Add source-bound actual local/global ranges and full mask/finite-domain witnesses; require exact earned operation result. No raw fullmodel gradients/QKV retained or separate arithmetic claim.',
      'prospective_late_binding':'Initial preparation-v1 and CPU preparation-v1 are HELD/nonrunnable with null qualification. Explicit --qualify validates actual required operation result, then seals fresh preparation-v2 and CPU preparation-v2; root separately admits these. No planned PASS or fabricated result SHA.',
      'bounded_cost_decision':work,'resource_policy':w.POLICY,'original8192_learner_guard_unchanged':True,
      'actual_model_numerical_or_genuine_GRPO_update_or_training_quality_qualified':False,'automatic_promotion':False})
    files=[worker,reader,w.KERNEL,Path(__file__),proofsource,proof,contract,oldprep,oldqualified,opprep,
           Path(w.original.__file__),HERE/'e2b_query_tiled_fullmodel_memory_readout_resume_20261008.py']
    sources={**old['source_sha256'],**op['source_sha256'],**{str(p):sha(p) for p in files}}
    qualified=None;version=1
    if qualify:
        assert w.QUALIFIED_RESULT.exists(),'Actual operation readout must exist; null/planned qualification cannot dispatch'
        qualified=link(w.QUALIFIED_RESULT)
        w.qualification({'required_operation_qualification':required,'qualified_operation':qualified})
        verdict=read(w.QUALIFIED_RESULT);closure=read(verdict['operation']['manifest']['path'])['source_sha256']
        for path,digest in closure.items():assert sha(path)==digest
        sources={**sources,**closure,str(w.QUALIFIED_RESULT):sha(w.QUALIFIED_RESULT)}
        for name in ('preparation','admitted_plan','manifest'):
            entry=verdict['operation'][name];sources[entry['path']]=entry['sha256']
        p1=HERE/(STEM+'preparation-v1.json');c1=HERE/(CSTEM+'preparation-v1.json')
        assert p1.exists() and c1.exists(),'Seal initial held prospective packet before qualification'
        sources.update({str(p1):sha(p1),str(c1):sha(c1)})
        version=2
    prep=copy.deepcopy(old)
    prep.update(schema='e2b_windowed_fp64_actual13187_fullmodel_memory_preparation_v'+str(version),
      worker=str(worker),worker_sha256=sha(worker),kernel_sha256=sha(w.KERNEL),policy=w.POLICY,
      source_sha256=sources,CPU_source_proof=link(proof),CPU_math_proof=op['CPU_source_semantic_admission_proof'],
      prospective_reader=link(reader),source_contract=link(contract),required_operation_qualification=required,
      qualified_operation=qualified,original_F32_memory_readout=link(oldqualified),bounded_cost_decision=work,
      resources={**old['resources'],'worker_seconds':170,'queue_seconds':180},
      native_route='Original BF16 model35q15v rank32/initialLoRA/FP32 headchunk128/model checkpoint; only attention uses local512 proved-zero key crops/globalfull with shared outer F64 casts/query512 nonreentrant tiles, original BF16 outputs/leaves.',
      decision='After actual original-case windowedF64 strict PASS, can the original actual13187 full-model432-score unit VJP finish with100finite trainable gradients and70complete layer/mask/domain witnesses under GPU0 30000MiB/16GiBhost/170s? This resolves only memory/lifetime fit, preserving original8192 learner guard and no optimizer.',
      hold_reason='Root owner/lease/source/resource admission; preparation-v1 cannot run until --qualify materializes actual operation binding into fresh v2.',
      dispatch_allowed=False,default_off=True,higher_precision_accuracy_qualified=False,
      all_K6_or_variance_qualified=False,automatic_promotion=False)
    pp=HERE/(STEM+'preparation-v'+str(version)+'.json');write(pp,prep)
    mf={'label':'e2b_windowed_fp64_actual13187_fullmodel_memory_resume_20261008_gpu0_v2',
      'kind':'diagnostic','diagnostic_timing':True,'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],
      'decision':prep['decision'],'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--run','--plan',
      str(HERE/(STEM+'admitted-plan-v2.json')),'--output','{output}'],'gpus':[0],
      'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'timeout_seconds':180,'max_gpu_memory_mib':{'0':30000},
      'environment':{},'source_sha256':{**sources,str(pp):sha(pp)}}
    mp=HERE/(STEM+'manifest-preparation-v'+str(version)+'.json');write(mp,mf)
    cp={'schema':'e2b_windowed_fp64_actual13187_memory_CPU_preparation_v'+str(version),
      'dispatch_admitted':False,'default_off':True,'reader':str(reader),'reader_sha256':sha(reader),'CPU_source_proof':link(proof),
      'source_contract':link(contract),'source_sha256':{**sources,str(pp):sha(pp)},
      'required_operation_qualification':required,'qualified_operation':qualified,'operation':None,
      'expected_job_label':mf['label'],'cost_limit':{'CPU_threads':1,'RAM_bytes':2*2**30,'worker_seconds':110,'external_seconds':120},
      'environment':{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
      'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(reader),'--run','--plan',str(HERE/(CSTEM+'admitted-plan-v2.json')),
      '--output',str(HERE/(CSTEM+'result-v1.json'))],
      'hold_reason':'Root binds actual completed memory job and original-case qualification after v2 materialization; no automatic dispatch or learner promotion.'}
    cpp=HERE/(CSTEM+'preparation-v'+str(version)+'.json');write(cpp,cp)
    return {'status':'FROZEN_HELD_QUALIFIED_BINDING' if qualify else 'FROZEN_HELD_AWAIT_ACTUAL_OPERATION_PASS',
      'worker':link(worker),'reader':link(reader),'GPUpreparation':link(pp),'manifest':link(mp),'CPUpreparation':link(cpp),
      'CPUproof':link(proof),'source_contract':link(contract),'sourcepins':len(sources),'F64_work_accounting':work}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qualify',action='store_true');a=p.parse_args()
    print(json.dumps(prepare(a.qualify),indent=2))
