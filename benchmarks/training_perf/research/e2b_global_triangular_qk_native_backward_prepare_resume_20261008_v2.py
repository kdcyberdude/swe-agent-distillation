"""Append-only role-paired native backward probe; no framework or payload calls."""
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
OLD=HERE/'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py'
STEM='e2b_global_triangular_qk_native_backward_'
WORKER=HERE/(STEM+'operation_resume_20261008_v2.py')
PROOF=HERE/(STEM+'source_proof_resume_20261008_v2.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


ROLE_SOURCE="""def pair_by_dscore_role(calls):
    require(len(calls)==2 and {row.get('actual_dScore_operand') for row in calls}=={'A','B'},
            'Exactly one actual dScore-left dQ and one dScore-right dK contraction required')
    return {('dQ' if row['actual_dScore_operand']=='A' else 'dK_transposed'):row for row in calls}
"""


def transformed():
    before=OLD.read_text()
    old_save="""            for arm,entries in outputs.items():
                for name,value in entries.items():
                    path=output/(arm+'-'+name+'-BF16.npy');np.save(path,value.view(torch.uint16).numpy(),allow_pickle=False)
                    retained.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,role=arm+'.'+name))
"""
    early="""            result.update(actual_ATen_call_ledger=ledger,active_score_bytes_exact_diagnostic=bool(score_equal),full_frame_bytes_exact_diagnostic=exact,
                          full_incoming_dScore_bytes_exact_diagnostic=incoming_equal)
"""+old_save
    new_check="""            result['QK_backward_native_candidate_call_metadata']=qk_backward
            ledger_path=output/'actual-QK-backward-call-ledger.json'
            write(ledger_path,dict(actual_ATen_call_ledger=ledger,QK_backward_native_candidate_call_metadata=qk_backward))
            result['retained_call_ledger']=dict(path=str(ledger_path),sha256=sha(ledger_path),bytes=ledger_path.stat().st_size)
            paired={arm:pair_by_dscore_role(calls) for arm,calls in qk_backward.items()}
            result['QK_backward_metadata_paired_by_actual_dScore_role']=paired
            require(paired['native']==paired['candidate'],'Actual role-paired native/candidate QK backward shapes/strides/dtypes differ')"""
    patches=[
        ('def full_metric(reference,bits):',ROLE_SOURCE+'\n\ndef full_metric(reference,bits):'),
        (old_save,''),
        ('            prior_link=plan[\'previous_frame_result\'];',early+'            prior_link=plan[\'previous_frame_result\'];'),
        ("                require(len(calls)==2,'Exactly two native dense QK backward contractions required')\n",''),
        ("            require(qk_backward['native']==qk_backward['candidate'],'Actual native/candidate QK backward shapes/strides/dtypes differ')",new_check),
        ("schema='e2b_global_triangular_QK_real_native_backward_candidate_v1'","schema='e2b_global_triangular_QK_real_native_backward_candidate_v2'")]
    after=before
    for old,new in patches:
        require(after.count(old)==1,'Unique v2 mechanical seam required:'+old[:80]);after=after.replace(old,new)
    recovered=after
    # Empty replacements are restored at their exact adjacent anchor.
    recovered=recovered.replace(new_check,patches[4][0])
    recovered=recovered.replace(early+'            prior_link=plan[\'previous_frame_result\'];','            prior_link=plan[\'previous_frame_result\'];')
    recovered=recovered.replace("                qk_backward[arm]=calls\n","                require(len(calls)==2,'Exactly two native dense QK backward contractions required')\n                qk_backward[arm]=calls\n")
    recovered=recovered.replace('            del captures;diagnostics[0]=False;timings={}',old_save+'            del captures;diagnostics[0]=False;timings={}')
    recovered=recovered.replace(patches[0][1],patches[0][0]).replace(patches[5][1],patches[5][0])
    require(recovered==before,'Exact original v1 source inverse required');compile(after,str(WORKER),'exec')
    return after,len(patches)


def main():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={47},'EmptyCUDA/sourceCPU47 required')
    require(not WORKER.exists() and not PROOF.exists(),'New immutable v2 files required')
    after,seams=transformed();namespace={'require':require};exec(ROLE_SOURCE,namespace);pair=namespace['pair_by_dscore_role']
    rows=[dict(actual_dScore_operand='A',A={'shape':[8,7436,7436],'stride':[55294096,7436,1],'dtype':'torch.bfloat16'},B={'role':'actual_K'},output={'role':'dQ'}),
          dict(actual_dScore_operand='B',A={'role':'actual_Q_transposed'},B={'role':'actual_dScore'},output={'role':'dK_transposed'})]
    require(pair(rows)==pair(list(reversed(rows))),'Role equality must preserve both contractions independent of call order')
    failures=0
    for mutation in ('duplicate_role','missing_call','shape','stride','dtype','output'):
        changed=copy.deepcopy(rows)
        if mutation=='duplicate_role':changed[1]['actual_dScore_operand']='A'
        elif mutation=='missing_call':changed.pop()
        elif mutation in ('shape','stride','dtype'):changed[0]['A'][mutation]='changed'
        else:changed[0]['output']={'role':'changed'}
        try:require(pair(rows)==pair(changed),'Synthetic changed contraction metadata rejected')
        except ValueError:failures+=1
    require(failures==6,'All role/operand/output inverse fixtures required')
    with WORKER.open('x') as stream:stream.write(after)
    failed=[]
    for index in (1,4):
        path=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_real_native_backward_resume_20261008_gpu{index}_v1/worker/whole-vjp-result.json'
        result=read(path);require(result['completed'] is False and result['error']['message']=='Actual native/candidate QK backward shapes/strides/dtypes differ','Preserved actual v1 first gate failure required')
        failed.append(dict(physical_GPU=index,result=ref(path),first_error=result['error'],actual_call_order_unobserved=True))
    proof=dict(status='SOURCE_ONLY_ROLE_PAIRED_BACKWARD_V2_READY',original_source=ref(OLD),worker=ref(WORKER),whole_source_inverse_exact=True,source_seam_count=seams,
        actual_v1_failures_retained=failed,ordering_hypothesis='V1 compares ordered lists. Actual ordering was not retained; v2 retains ledger before requiring equality by dScore operand role.',
        preserved_gates='Exactly two calls, one incoming dScore in A and one in B; every operand/output shape, stride and dtype equal for the corresponding contraction. All original full-frame/finite/future-zero/source/resource/lease gates unchanged.',
        changed_arithmetic=False,changed_native_backward_equations=False,call_sequence_is_not_a_contraction_operand_property=True,positive_reversed_order_fixture=True,negative_fixtures_passed=failures,
        framework_or_payload_calls=0,CPU=dict(affinity=[47],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    write(PROOF,proof);packets=[]
    for index in (1,4):
        base_path=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v1.json');base=read(base_path)
        prep_path=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v2.json');mf_path=HERE/(STEM+f'manifest_preparation_gpu{index}_resume_20261008_v2.json');ap=HERE/(STEM+f'admitted_plan_gpu{index}_resume_20261008_v2.json')
        sources={**base['source_sha256'],str(WORKER):sha(WORKER),str(Path(__file__).resolve()):sha(__file__),str(PROOF):sha(PROOF),str(base_path):sha(base_path)}
        prep=copy.deepcopy(base);prep.update(schema='e2b_global_triangular_QK_real_native_backward_preparation_v2',worker=str(WORKER),worker_sha256=sha(WORKER),preparation=str(prep_path),source_sha256=sources,
            hold_reason='Root reviews role-paired v2 source proof and preserved v1 failures before dispatch',cost_decision='Retain actual two contraction ledgers and all full-frame outputs before gates; require exact metadata for each actual incoming-dScore role. Original candidate arithmetic, references, resources and full-frame numerical classification unchanged.')
        write(prep_path,prep)
        mf=read(HERE/(STEM+f'manifest_preparation_gpu{index}_resume_20261008_v1.json'))
        mf.update(label=f'e2b_global_triangular_QK_real_native_backward_resume_20261008_gpu{index}_v2',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(ap),'--output','{output}'],decision=prep['cost_decision'],hold_reason=prep['hold_reason'],source_sha256={**sources,str(prep_path):sha(prep_path)})
        write(mf_path,mf);packets.append(dict(physical_GPU=index,preparation=ref(prep_path),manifest=ref(mf_path),proposed_AP=str(ap)))
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'No framework imports in source preparation')
    print(json.dumps(dict(packets=packets,proof=ref(PROOF),CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':main()
