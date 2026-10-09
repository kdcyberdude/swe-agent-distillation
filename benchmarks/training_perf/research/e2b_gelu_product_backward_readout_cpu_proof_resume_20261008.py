"""Tiny CPU semantic/admission proof; no actual retained array/error loads."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
import e2b_gelu_product_backward_readout_resume_20261008 as reader
from sft31_attention_tail_audit_v1 import values
from sft31_sdpa_fp64_reference_v1 import rounding
reader.np=np
checks=[]


def check(ok,name):
    if not ok:raise AssertionError(name)
    checks.append(name)


def rejects(fn,name):
    try:fn()
    except (ValueError,KeyError,AssertionError):checks.append(name);return
    raise AssertionError(name)


def put(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')
    return {'path':str(path),'sha256':reader.sha(path)}


def synthetic_admission(base):
    prep_path=base/'prep.json';plan_path=base/'plan.json';manifest_path=base/'manifest.json';job=base/'synthetic_job'
    (job/'worker').mkdir(parents=True);(job/'sources').mkdir()
    evidence=put(base/'authority.json',{'source':'synthetic'})
    prep={'dispatch_allowed':False,'default_off':True,'cases':reader.CASES,'policy':reader.POLICY,'source_sha256':{}}
    prep_pin=put(prep_path,prep);sources={prep_pin['path']:prep_pin['sha256'],evidence['path']:evidence['sha256']}
    executed={**prep,'dispatch_allowed':True,'source_sha256':sources,'root_source_admission':evidence}
    plan_pin=put(plan_path,executed)
    command=[str(reader.ROOT/'benchmarks/.venv/bin/python'),str(reader.WORKER),'--run','--plan',str(plan_path),'--output','{output}']
    manifest={'label':job.name,'kind':'diagnostic','diagnostic_timing':True,'environment':{},'gpus':[1],'cpu_threads':1,'worker_threads':1,
        'max_ram_gib':8,'timeout_seconds':180,'max_gpu_memory_mib':{'1':4096},'command':command,
        'source_sha256':{**sources,plan_pin['path']:plan_pin['sha256']},'decision':'synthetic'}
    manifest_pin=put(manifest_path,manifest);put(job/'job.json',manifest)
    actual=[c.replace('{output}',str(job/'worker')) for c in command]
    launch={'job_sha256':manifest_pin['sha256'],'command':actual,'gpus':[1],'uuids':[reader.UUID],'cores':[21],
        'environment':{'CUDA_VISIBLE_DEVICES':reader.UUID},'source_sha256':manifest['source_sha256'],'decision':'synthetic'}
    receipt={'label':job.name,'reason':'completed','exit_code':0,'timed_out':False,'wall_seconds':5.,'command':actual,'gpus':[1],'decision':'synthetic'}
    put(job/'launch.json',launch);put(job/'receipt.json',receipt);put(job/'worker/executed-plan.json',executed)
    for path,digest in manifest['source_sha256'].items():(job/'sources'/digest).write_bytes(Path(path).read_bytes())
    runtime={'schema':'e2b_gelu_product_backward_operation_v1','completed':True,'plan_sha256':plan_pin['sha256'],'UUID':reader.UUID,
        'capability':[12,0],'CPU_affinity':[21],'worker_seconds':4.,'peak_RSS_bytes':1<<20,'peak_allocator_reserved_bytes':1<<20,
        'inherited_leases':[4,5],'timing_diagnostic_only':True,'numerical_qualified':False,'training_quality_qualified':False,
        'automatic_promotion':False,'stages':[{'case':c,'tokens':t,'repeat_width':w} for c,t,w in reader.CASES]}
    put(job/'worker/backward-operation.json',runtime)
    plan={'expected_job_label':job.name,'operation':{'job':str(job),'manifest':manifest_pin,'admitted_plan':plan_pin,'preparation':prep_pin,
        'root_metadata':{'root_source_admission':evidence},'root_sources':{evidence['path']:evidence['sha256']}}}
    check(reader.admission(plan)[3]['exit_code']==0,'complete_synthetic_queue_archive_runtime_admission')
    for key,value,label in [('exit_code',1,'failed_GPU_receipt'),('wall_seconds',181.,'external_cost'),('timed_out',True,'GPU_timeout')]:
        changed={**receipt,key:value};put(job/'receipt.json',changed);rejects(lambda:reader.admission(plan),label)
    put(job/'receipt.json',receipt)
    for key,value,label in [('capability',[8,9],'wrong_arch'),('worker_seconds',121.,'inner_cost'),
        ('peak_RSS_bytes',9*2**30,'inner_RAM'),('peak_allocator_reserved_bytes',4*2**30,'allocator_cap'),
        ('inherited_leases',[4,4],'duplicate_lease'),('CPU_affinity',[22],'actual_core'),('automatic_promotion',True,'scope_promotion')]:
        put(job/'worker/backward-operation.json',{**runtime,key:value});rejects(lambda:reader.admission(plan),label)
    put(job/'worker/backward-operation.json',runtime)
    changed=copy.deepcopy(plan);changed['operation']['root_metadata']={};rejects(lambda:reader.admission(changed),'root_metadata_changed')
    changed=copy.deepcopy(plan);changed['operation']['root_sources']={};rejects(lambda:reader.admission(changed),'root_source_missing')
    (job/'sources'/plan_pin['sha256']).write_text('{}');rejects(lambda:reader.admission(plan),'archived_source_changed')


def main():
    began=time.monotonic()
    check(set(sys.modules).isdisjoint({'torch','triton','vllm'}),'no_framework_imports')
    finite=np.arange(65536,dtype=np.uint16);finite=finite[(finite&0x7f80)!=0x7f80]
    rounded,bits,_=rounding(values(finite));check(np.array_equal(bits,finite),'all_finite_BF16_fixedpoints_including_signedzero')
    points=np.array([1+2**-8,1+3*2**-8,1+2**-8+2**-26,-(1+2**-8+2**-26),2**-134,3*2**-134,2**-133],dtype=np.float64)
    check(rounding(points)[1].tolist()==[0x3f80,0x3f82,0x3f81,0xbf81,0,2,1],'direct_F64_RNE_ties_subnormals_double_round_trap')
    def gelu(x):return .5*x*(1+math.tanh(math.sqrt(2/math.pi)*(x+.044715*x*x*x)))
    for x in (-5.,-3.,-1.,0.,1.,3.,5.):
        ref,_=reader.reference(np.array([[x]]),np.ones((1,1)),np.ones((1,1)),np.ones((1,1)))
        h=1e-5;derivative=(gelu(x+h)-gelu(x-h))/(2*h)
        check(abs(float(ref['gG'][0,0])-derivative)<2e-9,'true_GELU_tanh_calculus_'+str(x))
    ref=np.array([[1e-10,1e-10],[1.,1.]]);actual=np.array([[1e-6,1e-6],[1.,1.]])
    m=reader.metric(ref,actual,rounding(actual)[1],math.sqrt(float(np.mean(ref*ref))))
    check(m['row_violations'].tolist()==[True,False],'perrow_RMS_not_relaxed_global_denominator')
    m=reader.metric(np.zeros((1,2)),np.array([[0.,2**-133]]),np.array([[0,1]],dtype=np.uint16),0.)
    check(m['row_violations'].tolist()==[True],'exact_zero_row_has_zero_budget')
    ttir=next((reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_gelu_product_backward_resume_20261008_gpu1_v2/worker/triton-cache').rglob('*.ttir'))
    source=ttir.read_text();check(reader.ir_boundary(source)['represented_BF16_gA_boundary'],'actual_TTIR_gA_rounding_boundary_sourceonly')
    renamed=source
    for name in ('G','U','A','DZ','DG','DU'):renamed=renamed.replace('%'+name+':','%arg'+str(('G','U','A','DZ','DG','DU').index(name))+':').replace('%'+name+' ','%arg'+str(('G','U','A','DZ','DG','DU').index(name))+' ')
    check(reader.ir_boundary(renamed)['represented_BF16_gA_boundary'],'numbered_TTIR_pointer_names')
    rejects(lambda:reader.ir_boundary(source.replace('arith.truncf %da :','arith.extf %da :')),'missing_gA_BF16_truncation')
    rejects(lambda:reader.ir_boundary(source.replace('arith.mulf %da_21, %2','arith.mulf %da, %2')),'unrounded_gA_bypass')
    rejects(lambda:reader.ir_boundary(source.replace('tt.store %6, %8','tt.store %1, %8')),'wrong_output_pointer')
    with tempfile.TemporaryDirectory() as temporary:synthetic_admission(Path(temporary))
    # Two tiny semantic rows over the real feature width; no retained payload read.
    gate=np.tile(np.array([[0.],[1.]],dtype=np.float64),(1,6144));up=np.ones_like(gate);incoming=np.ones_like(gate)
    activation=np.vectorize(gelu)(gate)
    original={n:rounding(v)[1][None] for n,v in {'G':gate,'U':up,'A':activation,'gZ':incoming}.items()}
    refs,dabits=reader.reference(*reader.inputs(original,0,2,1));original['gA']=dabits[None];original['gU']=rounding(refs['gU'])[1][None]
    outputs={'native_gA':dabits[None]}
    for arm in ('native','candidate'):
        for n in ('gG','gU'):outputs[arm+'_'+n]=rounding(refs[n])[1][None]
    summary=reader.summarize_case(original,outputs,2,1)
    check(summary['full_same_represented_BF16_boundary_pass'] and all(m['coordinate_and_row_gates_pass'] for m in summary['metrics'].values()),'full_tiny_semantic_reference_floor_pass')
    outputs['candidate_gG']=outputs['candidate_gG'].copy();outputs['candidate_gG'][0,0,0]=0x4000
    summary=reader.summarize_case(original,outputs,2,1)
    check(not summary['metrics']['candidate_gG']['coordinate_and_row_gates_pass'] and summary['metrics']['native_gG']['coordinate_and_row_gates_pass'],
        'candidate_error_retained_native_independent')
    result=subprocess.run([sys.executable,str(Path(reader.__file__))],capture_output=True,text=True,check=True)
    check(json.loads(result.stdout)=={'dispatch_allowed':False,'GPU_calls':0,'framework_imports':0,'payload_reads':0},'defaultoff_zero_reads')
    report={'schema':'e2b_gelu_product_backward_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(Path(reader.__file__)):reader.sha(reader.__file__),str(Path(__file__)):reader.sha(__file__)},
        'compiled_TTIR_source_only':{'path':str(ttir),'sha256':reader.sha(ttir)},'CPU':{'seconds':time.monotonic()-began,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'affinity':sorted(os.sched_getaffinity(0))},
        'actual_output_arrays_or_errors_read':False,'framework_imports':0,'GPU_calls':0,
        'scope':'Fullsynthetic queue/archive/runtime plus tiny NumPy calculus/RNE/rows/SSA tests; real compiled text only, no actual proof/fixture values.'}
    path=HERE/'e2b-gelu-product-backward-readout-resume-20261008-CPU-proof-v1.json'
    with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'CPU':report['CPU']}))


if __name__=='__main__':main()
