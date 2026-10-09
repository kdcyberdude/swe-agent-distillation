"""Held streaming all8 CPU reader and metadata-only binding after actual GPU C0."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
BASE='e2b_global_triangular_qk_current_all8_'
READER=HERE/(BASE+'readout_resume_20261008_v1.py')
PREP=HERE/(BASE+'readout_preparation_resume_20261008_v1.json')
MF=HERE/(BASE+'readout_manifest_preparation_resume_20261008_v1.json')
PROOF=HERE/(BASE+'readout_source_proof_resume_20261008_v1.json')
ACTUAL_DRAFT=HERE/(BASE+'readout_actual_input_draft_resume_20261008_v1.json')
ACTUAL_MF=HERE/(BASE+'readout_manifest_actual_preparation_resume_20261008_v1.json')
AP=HERE/(BASE+'readout_admitted_plan_resume_20261008_v1.json')
OUTPUT=HERE/(BASE+'independent_readout_result_resume_20261008_v1.json')
GP=HERE/(BASE+'preparation_resume_20261008_v1.json')
OLD=HERE/'e2b_global_triangular_qk_current_operation_readout_resume_20261008_v1.py'


def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(path):return dict(path=str(path),sha256=sha(path))
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def prepare():
    started=time.monotonic();require(os.sched_getaffinity(0)=={47} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Source-only CPU47/emptyCUDA required')
    require(not any(p.exists() for p in (READER,PREP,MF,PROOF)),'Fresh prospective reader files required')
    gp=read(GP);before=OLD.read_text();after=before;patches=[]
    def patch(a,b):
        nonlocal after
        require(after.count(a)==1,'Unique streaming all8 reader seam:'+a[:100]);after=after.replace(a,b);patches.append(dict(before=a,after=b))
    patch('"""Independent CPU qualification of the retained current head0 QK screen."""','"""Independent streaming CPU qualification of saved current all8 QK scores."""')
    patch("r['new_F64_GEMMs']==1","r['new_F64_GEMMs']==len(r['references'])-1<=7 and r['reused_F64_heads']==[0]")
    begin="    retained={link['role']:link for link in r['retained_arrays']};"
    end="    kernel=r['compiled_kernel'];"
    i,j=after.index(begin),after.index(end);oldblock=after[i:j]
    newblock="""    retained={link['role']:link for link in r['retained_arrays']};require(set(retained)=={'native','candidate'} and len(r['retained_arrays'])==2,'Exact two saved actual all8 outputs required')
    references=r['references'];count=len(references);require(1<=count<=8 and [x['head'] for x in references]==[c['head'] for c in r['cases']]==list(range(count)) and r['full8_numerical_coverage']==(count==8),'Exact prospective head order/no bypass coverage required')
    require(references[0]==dict(head=0,reused=True,**{k:v for k,v in prep['head0_reference'].items() if k!='stat'}) and all(not x['reused'] for x in references[1:]),'Only earned head0 reference reused')
    def header(link,dtype,expected_shape,reused=False):
        p=Path(link['path']);require((reused and str(p)==prep['head0_reference']['path'] or not reused and p.parent==job/'worker') and p.stat().st_size==link['bytes'] and sha(p)==link['sha256'],'Complete actual saved array changed')
        with p.open('rb') as f:
            require(np.lib.format.read_magic(f)==(1,0),'Pinned NPYv1 required');shape,fortran,dt=np.lib.format.read_array_header_1_0(f);offset=f.tell()
        require(shape==expected_shape and not fortran and dt==np.dtype(dtype) and offset+math.prod(shape)*dt.itemsize==link['bytes'],'Complete C-order array/header required')
        return offset
    offsets={a:header(link,'<u2',(1,8,N,N)) for a,link in retained.items()};cases=[];captured_metrics=None;repetition=None;captured_future_nonzero=None
    for head,reference in enumerate(references):
        offset=header(reference,'<f8',(N,N),reused=head==0);ref=np.memmap(reference['path'],mode='r',dtype='<f8',offset=offset,shape=(N,N))
        replay={a:np.memmap(link['path'],mode='r',dtype='<u2',offset=offsets[a]+head*N*N*2,shape=(N,N)) for a,link in retained.items()}
        metrics={a:summarize(ref,bits) for a,bits in replay.items()}
        for a,m in metrics.items():
            require(all(m[k]==r['cases'][head]['metrics'][a][k] for k in ('coordinate_failures','each_row_failures','error_over_budget_histogram','coordinate_and_each_row_gates_pass')),'Independent strict error counts/distribution differ:'+str(head)+'/'+a)
        future=sum(int(np.count_nonzero(replay['candidate'][row,row+1:])) for row in range(N))
        differences=sum(int(np.count_nonzero(replay['native'][row,:row+1]!=replay['candidate'][row,:row+1])) for row in range(N))
        if head==0:
            captured_metrics={a:summarize(ref,bits) for a,bits in captured.items()};repetition={a:bool(np.array_equal(captured[a],replay[a])) for a in replay}
            for a,m in captured_metrics.items():require(all(m[k]==r['head0_captured_metrics'][a][k] for k in ('coordinate_failures','each_row_failures','error_over_budget_histogram','coordinate_and_each_row_gates_pass')),'Captured head0 original strict metrics differ')
            require(repetition==r['captured_replayed_head0_BF16_exact_diagnostic'],'Actual captured/replayed head0 diagnostic differs')
            captured_future_nonzero=sum(int(np.count_nonzero(captured['candidate'][row,row+1:])) for row in range(N))
        cases.append(dict(head=head,metrics=metrics,candidate_future_positive_zero_failures=future,active_native_candidate_BF16_differences_diagnostic=differences));del replay,ref
    require(all(c['candidate_future_positive_zero_failures']==0 for c in cases) and captured_future_nonzero==0,'Actual candidate future positive-zero semantic gate failed')
    passed=count==8 and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases)
    require(r['numerical_status']==('ALL8_CURRENT_ACTIVE_QK_STRICT_PASS' if passed else 'FIRST_CANDIDATE_STRICT_FAILURE_RETAINED') and (passed or not cases[-1]['metrics']['candidate']['coordinate_and_each_row_gates_pass']) and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases[:-1]),'Exact original first-failure stop/status required')
    links=[*references,*retained.values()]
"""
    patch(oldblock,newblock)
    patch("<=2**30,'Retained1GiB output cap exceeded'","<=6*2**30,'Retained6GiB output cap exceeded'")
    begin="    passed=all(metrics[kind]['candidate']['coordinate_and_each_row_gates_pass'] for kind in metrics)"
    i=after.index(begin);j=after.index('\n\n\ndef main():',i);oldreturn=after[i:j]
    newreturn="""    return dict(status='ACTUAL_CURRENT_ALL8_QK_SOURCE_AND_F64_PASS' if passed else 'ACTUAL_CURRENT_ALL8_QK_NUMERICAL_FAILURE_RETAINED',operation=b,actual_GPU_receipt=receipt,cases=cases,
        all8_candidate_arithmetic_qualified=passed,native_reference_failures_are_diagnostic=True,policy=prep['numerical_policy'],head0_captured_metrics=captured_metrics,captured_replayed_head0_BF16_exact_diagnostic=repetition,
        head0_candidate_future_positive_zero_failures=captured_future_nonzero,timings=r['timings'],ratio_to_native=r['ratio_to_native'],compiled_kernel=kernel,actual_owned_sources=r['actual_owned_sources'],fixture=fixture,references=references,retained_arrays=r['retained_arrays'],
        fresh_reference_GEMMs=0,head0_reference_reused=True,full_attention_VJP_qualified=False,current_training_recipe_qualified=False,automatic_promotion=False)"""
    patch(oldreturn,newreturn)
    recovered=after
    for p in reversed(patches):recovered=recovered.replace(p['after'],p['before'])
    require(recovered==before,'Whole earned CPU reader source inverse differs');compile(after,str(READER),'exec');ast.parse(after)
    with READER.open('x') as f:f.write(after)
    proof=dict(status='HELD_STREAMING_ALL8_CPU_READER_SOURCE_INVERSE_PASS',qualified_reader=link(OLD),new_reader=link(READER),source_inverse_exact=True,source_seams=patches,
        unchanged_metric_and_original_budgets=True,one_head_mapped_at_once=True,complete_byte_hashes_and_all8_rows_outliers_distributions=True,first_candidate_failure_preserved=True,
        source_only=True,reference_fixture_array_payload_bytes_hashed=0,fresh_reference_GEMMs=0,framework_GPU_queue_calls=0,
        CPU=dict(core=47,seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(PROOF,proof);sources=dict(gp['source_sha256'])
    for p in (READER,Path(__file__).resolve(),OLD,PROOF,GP):sources[str(p)]=sha(p)
    base=dict(schema='e2b_global_triangular_QK_current_all8_CPU_preparation_v1',default_off=True,dispatch_admitted=False,hold_reason='Actual all8 GPU C0 metadata binding and root CPU admission required',preparation=str(PREP),reader=str(READER),reader_sha256=sha(READER),expected_job_label='e2b_global_triangular_QK_current_all8_resume_20261008_gpu1_v1',operation=None,numerical_policy=gp['numerical_policy'],source_sha256=sources,
        resource=dict(cpu_threads=1,math_threads=1,max_RAM_GiB=2,AS_bytes=2*2**30,worker_seconds=120,queue_seconds=150),proposed_CPU_output=str(OUTPUT),automatic_promotion=False)
    write(PREP,base)
    mf=dict(label='e2b_global_triangular_QK_current_all8_independent_CPU_resume_20261008_v1',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=2,timeout_seconds=150,max_gpu_memory_mib={},environment={},diagnostic_timing=True,dispatch_allowed=False,hold_reason=base['hold_reason'],automatic_promotion=False,decision='Independently assess saved actual current all8 QK scores/references with unchanged original gates and no reference GEMMs.',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(AP),'--output',str(OUTPUT)],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,mf);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(preparation=link(PREP),manifest=link(MF),proof=link(PROOF),operation='UNBOUND',output_parent_exists=OUTPUT.parent.is_dir(),CPU_seconds=time.monotonic()-started)))


def bind(job,admitted_plan,manifest):
    require(os.sched_getaffinity(0)=={47} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Metadata-only CPU47/emptyCUDA required')
    job,admitted_plan,manifest=map(lambda p:Path(p).resolve(),(job,admitted_plan,manifest));ap,mf=map(read,(admitted_plan,manifest));receipt=read(job/'receipt.json');launch=read(job/'launch.json');gp=read(GP)
    require(job.name==mf['label']=='e2b_global_triangular_QK_current_all8_resume_20261008_gpu1_v1' and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and read(job/'job.json')==mf
        and mf['source_sha256']==launch['source_sha256']=={**ap['source_sha256'],str(admitted_plan):sha(admitted_plan)},'Exact actual all8 GPU C0 required')
    for k,v in gp.items():
        if k not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):require(ap[k]==v,'Original all8 GPU contract changed:'+k)
    result_path=job/'worker/current-operation-result.json';r=read(result_path);require(r['completed'] and r['error'] is None and r['plan_sha256']==sha(admitted_plan) and r['worker_sha256']==gp['worker_sha256'],'Actual source-bound all8 result required')
    b=copy.deepcopy(read(PREP));b.update(preparation=str(ACTUAL_DRAFT),operation=dict(job=str(job),preparation=link(GP),admitted_plan=link(admitted_plan),manifest=link(manifest),operation_result=link(result_path),fixture_qualification=link(job/'worker/fixture-qualification.json')))
    b['source_sha256'].update(ap['source_sha256'])
    for p in (PREP,MF,Path(__file__).resolve(),admitted_plan,manifest,result_path,job/'worker/fixture-qualification.json',job/'job.json',job/'launch.json',job/'receipt.json'):b['source_sha256'][str(p)]=sha(p)
    write(ACTUAL_DRAFT,b);cpu=read(MF);cpu.update(hold_reason='Exact all8 GPU C0 bound; root admits source/resources and strict CPU arithmetic readout',source_sha256={**b['source_sha256'],str(ACTUAL_DRAFT):sha(ACTUAL_DRAFT)})
    write(ACTUAL_MF,cpu);print(json.dumps(dict(status='HELD_ACTUAL_ALL8_CPU_INPUT_BOUND',preparation=link(ACTUAL_DRAFT),manifest=link(ACTUAL_MF),proposed_AP=str(AP),proposed_output=str(OUTPUT),source_count=len(cpu['source_sha256']),prospective_archive_bytes=sum(Path(p).stat().st_size for p in cpu['source_sha256']),array_or_reference_payload_bytes_hashed=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bind',action='store_true');p.add_argument('--job',type=Path);p.add_argument('--admitted-plan',type=Path);p.add_argument('--manifest',type=Path);a=p.parse_args()
    if a.bind:require(a.job and a.admitted_plan and a.manifest,'Exact actual metadata inputs required');bind(a.job,a.admitted_plan,a.manifest)
    else:prepare()
