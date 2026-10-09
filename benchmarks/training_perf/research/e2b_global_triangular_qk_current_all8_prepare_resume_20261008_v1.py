"""Append-only all8 current-input QK screen, reusing the earned head0 reference."""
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
WORKER=HERE/(BASE+'operation_resume_20261008_v1.py')
PREP=HERE/(BASE+'preparation_resume_20261008_v1.json')
MF=HERE/(BASE+'manifest_preparation_resume_20261008_v1.json')
PROOF=HERE/(BASE+'source_proof_resume_20261008_v1.json')
GUIDE=HERE/(BASE+'root_admission_guide_resume_20261008_v1.json')
AP=HERE/(BASE+'admitted_plan_resume_20261008_v1.json')
OLD=HERE/'e2b_global_triangular_qk_current_operation_resume_20261008_v1.py'
OLD_PREP=HERE/'e2b_global_triangular_qk_current_operation_preparation_resume_20261008_v1.json'
CPUAP=HERE/'e2b_global_triangular_qk_current_operation_readout_admitted_plan_resume_20261008_v1.json'
CPUMF=HERE/'e2b_global_triangular_qk_current_operation_readout_manifest_resume_20261008_v1.json'
CPURESULT=HERE/'e2b_global_triangular_qk_current_operation_independent_readout_result_resume_20261008_v1.json'
CPUJOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_current_head0_independent_CPU_resume_20261008_v1'


def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(path):return dict(path=str(path),sha256=sha(path))
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def prepare():
    began=time.monotonic();require(os.sched_getaffinity(0)=={47} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Source-only CPU47/emptyCUDA required')
    require(not any(p.exists() for p in (WORKER,PREP,MF,PROOF,GUIDE)),'Fresh immutable all8 outputs required')
    earned=read(CPURESULT);cpuap,cpumf=map(read,(CPUAP,CPUMF));receipt=read(CPUJOB/'receipt.json');launch=read(CPUJOB/'launch.json')
    require(sha(CPUAP)=='aed07e65d020195c1fd10f76e8c883e51d50188cc020aeae48e36e7cc33a97ea' and sha(CPUMF)=='9751c5f07fc21bfe4e4250c5fd7fbbf334a5b5de2cd8e2b4960272cd680e1986'
        and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and read(CPUJOB/'job.json')==cpumf
        and cpumf['source_sha256']==launch['source_sha256']=={**cpuap['source_sha256'],str(CPUAP):sha(CPUAP)}
        and earned['status']=='ACTUAL_CURRENT_HEAD0_QK_SOURCE_AND_F64_PASS' and earned['candidate_head0_arithmetic_qualified'] and earned['reference_reused'] and earned['fresh_reference_GEMMs']==0,'Actual strict head0 source/F64 qualification required')
    prep=read(OLD_PREP);require(sha(OLD)=='4bf2df423243c6d42a7e9d51426b5569dcc2c0773034c5558a1336f782fb6c9a' and earned['fixture']['actual_current_call']==prep['actual_call'] and earned['fixture']['path']==prep['fixture']['path'],'Exact unchanged current represented-input reference contract required')
    ref=earned['reference'];p=Path(ref['path']);st=p.stat();require(ref['sha256']=='6b43f765061550ef67043b55c86289a684d14bde763e6e5c2df8419701adb6a7' and ref['bytes']==442471880 and st.st_size==ref['bytes'],'Earned head0 reference metadata required')
    ref={**ref,'stat':[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]}
    before=OLD.read_text();after=before;patches=[]
    def patch(old,new):
        nonlocal after
        require(after.count(old)==1,'Unique all8 extension source seam:'+old[:100]);after=after.replace(old,new);patches.append(dict(before=old,after=new))
    patch('"""Default-off earliest actual current QK FP64 operation qualification."""','"""Default-off all8 actual current QK FP64 extension with earned head0 reuse."""')
    patch("        from e2b_actor_density_v1 import inherited_leases,LAB,sample","""        earned_link=plan['qualified_head0'];earned=read(earned_link['result']['path']);cp=read(earned_link['admitted_plan']['path']);cm=read(earned_link['manifest']['path']);cj=Path(earned_link['job']);cr=read(cj/'receipt.json');cl=read(cj/'launch.json')
        require(cr['exit_code']==0 and cr['reason']=='completed' and not cr['timed_out'] and not cr.get('resource_violation') and read(cj/'job.json')==cm and cm['source_sha256']==cl['source_sha256']=={**cp['source_sha256'],earned_link['admitted_plan']['path']:earned_link['admitted_plan']['sha256']},'Actually earned independent CPU head0 closure required')
        require(earned['status']=='ACTUAL_CURRENT_HEAD0_QK_SOURCE_AND_F64_PASS' and earned['candidate_head0_arithmetic_qualified'] and earned['fixture']['sha256']==fixture_sha and earned['fixture']['actual_current_call']==record and earned['reference']=={k:v for k,v in plan['head0_reference'].items() if k!='stat'},'Same represented input and full reference contract required')
        ref0=plan['head0_reference'];rp=Path(ref0['path']);rs=rp.stat();require([rs.st_dev,rs.st_ino,rs.st_size,rs.st_mtime_ns]==ref0['stat'] and sha(rp)==ref0['sha256'],'Earned complete head0 F64 reference changed')
        from e2b_actor_density_v1 import inherited_leases,LAB,sample""")
    old="""            reference=(q[0,0].double()@key.double().T).cpu().numpy();ref_path=output/'current-head0-QK-reference64.npy';np.save(ref_path,reference,allow_pickle=False)
            metrics={kind:{a:summarize(reference,bits) for a,bits in values.items()} for kind,values in (('captured',captured),('replayed',replay))}
            retained=[]
            for a,bits in replay.items():
                p=output/(a+'-head0-QK-BF16.npy');np.save(p,bits,allow_pickle=False);retained.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,role=a))"""
    new="""            retained=[]
            for a,value in outputs.items():
                p=output/(a+'-all8-QK-BF16.npy');np.save(p,value.cpu().view(torch.uint16).numpy(),allow_pickle=False);retained.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,role=a))
            arrays={a:np.load(link['path'],mmap_mode='r',allow_pickle=False) for a,link in ((x['role'],x) for x in retained)}
            require(all(value.shape==(1,8,N,N) and value.dtype==np.uint16 for value in arrays.values()),'Complete saved actual all8 BF16 outputs required')
            references=[];cases=[];new_refs=0;head0_captured_metrics=None
            for head in range(8):
                if head==0:
                    reference=np.load(ref0['path'],mmap_mode='r',allow_pickle=False);reference_link={k:v for k,v in ref0.items() if k!='stat'}
                else:
                    reference=(q[0,head].double()@key.double().T).cpu().numpy();ref_path=output/('current-head'+str(head)+'-QK-reference64.npy');np.save(ref_path,reference,allow_pickle=False);new_refs+=1
                    reference_link=dict(path=str(ref_path),sha256=sha(ref_path),bytes=ref_path.stat().st_size)
                require(reference.shape==(N,N) and reference.dtype==np.float64 and bool(np.isfinite(reference).all()),'Complete same-input head F64 reference required')
                metrics={a:summarize(reference,bits[0,head]) for a,bits in arrays.items()}
                if head==0:head0_captured_metrics={a:summarize(reference,bits) for a,bits in captured.items()}
                references.append(dict(head=head,reused=head==0,**reference_link));cases.append(dict(head=head,metrics=metrics))
                del reference;gate()
                if not metrics['candidate']['coordinate_and_each_row_gates_pass']:break
            del arrays"""
    patch(old,new)
    patch("require(ref_path.stat().st_size+sum(link['bytes'] for link in retained)+sum(link['bytes'] for link in artifacts.values())<=2**30,'Retained1GiB output envelope exceeded')","require(sum(link['bytes'] for link in references)+sum(link['bytes'] for link in retained)+sum(link['bytes'] for link in artifacts.values())<=6*2**30,'Retained6GiB complete reference/output envelope exceeded')")
    patch("scope='Earliest actual current rank1 warmup head0 only; all8 true represented inputs for allocation-inclusive operation timing, no incoming-gradient/fullattention or full-training qualification.'","scope='All8 actual current rank1 warmup Q/sharedK raw-QK score arithmetic extension; original incoming-gradient/fullattention and full-training qualification remain unassessed.'")
    patch("metrics=metrics,captured_replayed_BF16_exact_diagnostic=repeatability","cases=cases,head0_captured_metrics=head0_captured_metrics,captured_replayed_head0_BF16_exact_diagnostic=repeatability")
    patch("numerical_status={kind:{a:m['coordinate_and_each_row_gates_pass'] for a,m in values.items()} for kind,values in metrics.items()},new_F64_GEMMs=1,reference=dict(path=str(ref_path),sha256=sha(ref_path),bytes=ref_path.stat().st_size)","numerical_status='ALL8_CURRENT_ACTIVE_QK_STRICT_PASS' if len(cases)==8 and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases) else 'FIRST_CANDIDATE_STRICT_FAILURE_RETAINED',full8_numerical_coverage=len(cases)==8,new_F64_GEMMs=new_refs,reused_F64_heads=[0],references=references")
    recovered=after
    for p in reversed(patches):recovered=recovered.replace(p['after'],p['before'])
    require(recovered==before,'Whole current operation source inverse differs');compile(after,str(WORKER),'exec');ast.parse(after)
    with WORKER.open('x') as f:f.write(after)
    proof=dict(status='HELD_ALL8_CURRENT_QK_SOURCE_INVERSE_AND_EARNED_REFERENCE_REUSE_PASS',original_worker=link(OLD),new_worker=link(WORKER),source_inverse_exact=True,source_seams=patches,
        earned_head0_CPU_result=link(CPURESULT),earned_head0_CPU_admission=link(CPUAP),earned_head0_CPU_manifest=link(CPUMF),head0_reference=ref,
        same_actual_current_inputs=True,no_synthetic_heads=True,original_kernel_metric_flags_strides_and_math_unchanged=True,
        original_policy={**prep['numerical_policy'],'heads':list(range(8))},reference_GEMMs=dict(reused_head0=1,new_maximum=7,stop_first_candidate_strict_failure=True),native_failures_and_native_bit_differences_diagnostic=True,
        no_model_reload=True,current_gradient_or_fullattention_or_training_quality_qualified=False,
        estimated_new_output_bytes=7*442471880+2*(8*7437*7437*2+128),retained_including_external_head0_reference_bytes=8*442471880+2*(8*7437*7437*2+128),
        reference_or_fixture_payload_bytes_read_hashed=0,framework_GPU_queue_calls=0,
        CPU=dict(core=47,math=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(PROOF,proof);updated=copy.deepcopy(prep);updated.update(schema='e2b_global_triangular_QK_current_all8_preparation_v1',preparation=str(PREP),worker=str(WORKER),worker_sha256=sha(WORKER),head0_reference=ref,
        qualified_head0=dict(job=str(CPUJOB),result=link(CPURESULT),admitted_plan=link(CPUAP),manifest=link(CPUMF)),numerical_policy=proof['original_policy'],
        hold_reason='Root all8 current-input arithmetic admission/leased G1 allocation required',cost_decision='Qualify all8 real current warmup QK heads without a model reload; reuse independently earned head0 F64, compute only seven new full references, retain native controls and stop first candidate strict failure. No fullattention/training promotion.')
    updated['resource'].update(retained_bytes=6*2**30,reference_bytes=7*442471880)
    sources={**updated['source_sha256'],**cpuap['source_sha256']}
    for p in (WORKER,Path(__file__).resolve(),PROOF,OLD_PREP,CPURESULT,CPUAP,CPUMF,CPUJOB/'job.json',CPUJOB/'launch.json',CPUJOB/'receipt.json'):sources[str(p)]=sha(p)
    updated['source_sha256']=sources;write(PREP,updated)
    mf=read(HERE/'e2b_global_triangular_qk_current_operation_manifest_preparation_resume_20261008_v1.json');mf.update(label='e2b_global_triangular_QK_current_all8_resume_20261008_gpu1_v1',hold_reason=updated['hold_reason'],decision=updated['cost_decision'],command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(AP),'--output','{output}'],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,mf)
    guide=dict(status='HELD_ROOT_ALL8_ADMISSION_REQUIRED',preparation=link(PREP),manifest=link(MF),proof=link(PROOF),proposed_AP=str(AP),
        source_formula='AP sources = prepared sources + prep/MF/rootreview pins; add root_source_admission path/SHA. AP never selfpins. Queue MF sources = final AP sources + AP path/SHA.',
        protected_changes='Only default_off=False, dispatch_allowed=True, hold_reason=None, expanded source_sha256 and root_source_admission field. Original G1/1CPU/math1/16GiBhost/12GiBGPU/180worker210queue and all strict budgets unchanged.',
        source_count=len(mf['source_sha256']),prospective_archive_bytes=sum(Path(p).stat().st_size for p in mf['source_sha256']),reference_payload_archived=False,
        future_G4='After all8 strict accuracy earned, optional source-bound SM89 replay may reuse all8 saved references and outputs with0 new FP64 GEMMs; timing stays diagnostic.',queue_or_GPU_dispatch=False)
    write(GUIDE,guide);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(preparation=link(PREP),manifest=link(MF),proof=link(PROOF),guide=link(GUIDE),head0_reference=ref,source_count=guide['source_count'],prospective_archive_bytes=guide['prospective_archive_bytes'],CPU_seconds=time.monotonic()-began)))


if __name__=='__main__':prepare()
