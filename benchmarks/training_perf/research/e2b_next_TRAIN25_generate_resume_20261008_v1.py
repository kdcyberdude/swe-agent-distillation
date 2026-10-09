"""Metadata-only qualified TRAIN23 facades to independently selected TRAIN25."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
ref=lambda p:dict(path=str(Path(p).absolute()),sha256=sha(p))


def unhook(source):
    from e2b_next_TRAIN23_generate_resume_20261008_v1 import unhook as old_unhook
    return old_unhook(source.replace('task25-qualified-summary-original-image','task23-qualified-summary-original-image')).replace('task23-qualified-summary-original-image','task25-qualified-summary-original-image')


def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    prespec=HERE/'e2b-next-TRAIN25-independent-selection-resume-20261008-prespec-v1.json';assert sha(prespec)=='e0153b40b7c16c5a4fa9a47ae04160a1d49e962eb2f3678d7c06731900ced3e4'
    reset_path=HERE/'e2b-next-TRAIN25-snapshot-reset-evidence-resume-20261008-v1.json';assert sha(reset_path)=='59823e3e7063d2a49f741f26e107ac2a9eac8b1172d1ac35f4cbd26e5d6c693c'
    reset=read(reset_path);assert reset['status']=='EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number']==25 and reset['task_id']=='fastapi_14361' and reset['temporary_removed_after_exit']
    receipt_path=HERE/'e2b-next-TRAIN25-root-reset-runner-receipt-resume-20261009-v1.json';receipt=read(receipt_path)
    assert receipt['exit_code']==0 and receipt['resource_violation'] is None and receipt['CPU44_allocation_released'] and receipt['reset_result']==ref(reset_path)
    prior_path=HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json';assert sha(prior_path)=='0ea2d18430127974ac2f02459f7a5cdad7131b89158cb5c20011e206f7935b2c'
    prior=read(prior_path);assert prior['all6_qualified'] and prior['task_number']==23 and prior['task_id']=='fastapi_15023' and prior['actual_real_rewards']==[0.]*6 and prior['population_reward_variance']==0 and prior['original_zero_variance_skip_required'] and prior['optimizer_updates'] is None
    assert read(prespec)['previous_complete_original_group']==ref(prior_path)
    qualified=read(HERE/'e2b-next-TRAIN23-resume-20261008-admitted-plan-v2.json');pending=[];deltas=[]
    for kind in ('group','episode','collector','readout','image_alias'):
        old=HERE/('e2b_next_TRAIN23_'+kind+'_resume_20261008_v1.py');assert sha(old)==qualified['source_sha256'][str(old)]
        before=old.read_text();pairs=[('TRAIN23','TRAIN25'),('task23','task25'),('fastapi_15023','fastapi_14361')]
        if kind=='group':pairs.append(("spec['task_number'] == 23","spec['task_number'] == 25"))
        if kind=='readout':pairs.append(("'task_number':23","'task_number':25"))
        if kind in ('group','episode'):
            values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(before).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
            updated=dict(PRESPEC_SHA=sha(prespec),RESET_SHA=sha(reset_path),SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind=='group' else dict(UPSTREAM_SHA=reset['primary_upstream']['sha256'],BASE=reset['reset']['base_commit'],HEAD=reset['reset']['snapshot_head'],TREE=reset['reset']['snapshot_tree'],SNAPSHOT_SHA=reset['snapshot']['sha256'])
            pairs.extend((values[k],v) for k,v in updated.items())
        after=before
        for a,b in pairs:after=after.replace(a,b)
        recovered=after
        for a,b in reversed(pairs):recovered=recovered.replace(b,a)
        assert recovered==before;ast.parse(after);new=HERE/('e2b_next_TRAIN25_'+kind+'_resume_20261008_v1.py');assert not new.exists();pending.append((new,after))
        deltas.append(dict(qualified_source=ref(old),new_source_path=str(new),metadata_bindings=pairs,inverse_exact=True,target_exit_guard_unchanged=kind=='collector'))
    old_prepare=HERE/'e2b_next_TRAIN23_prepare_resume_20261008_v3.py';before=old_prepare.read_text()
    after=before.replace('TRAIN23','TRAIN25').replace('task23','task25').replace('fastapi_15023','fastapi_14361').replace('FASTAPI15023','FASTAPI14361')
    after=after.replace("'task_number':23","'task_number':25")
    oldblock="""    earned20=read(HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json')
    group.require(earned20['all6_qualified'] is True and earned20['task_number']==20 and earned20['task_id']=='rich_3777'
        and earned20['actual_real_rewards']==[0.]*6 and earned20['population_reward_variance']==0
        and earned20['original_zero_variance_skip_required'] is True and earned20['optimizer_updates'] is None
        and spec['previous_complete_original_group']==ref(HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json'),
        'Actual original earned TRAIN20 must precede TRAIN25')"""
    newblock="""    earned23=read(HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json')
    group.require(group.sha(HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json')=='0ea2d18430127974ac2f02459f7a5cdad7131b89158cb5c20011e206f7935b2c'
        and earned23['all6_qualified'] is True and earned23['task_number']==23 and earned23['task_id']=='fastapi_15023'
        and earned23['actual_real_rewards']==[0.]*6 and earned23['population_reward_variance']==0
        and earned23['original_zero_variance_skip_required'] is True and earned23['optimizer_updates'] is None
        and spec['previous_complete_original_group']==ref(HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json'),
        'Actual original earned TRAIN23 must precede TRAIN25')
    sources[str(HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json')]=group.sha(HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json')
    sources[str(HERE/'e2b-next-TRAIN23-resume-20261008-admitted-plan-v2.json')]=group.sha(HERE/'e2b-next-TRAIN23-resume-20261008-admitted-plan-v2.json')"""
    assert after.count(oldblock)==1;after=after.replace(oldblock,newblock)
    # The final qualified23 preparer is the generation basis; no synthetic renamed23 generator is needed.
    after=after.replace("HERE/'e2b_next_TRAIN25_prepare_generate_resume_20261008_v1.py'","HERE/'e2b_next_TRAIN25_generate_resume_20261008_v1.py'")
    after=after.replace("HERE/'e2b-next-TRAIN25-preparer-generation-proof-resume-20261008-v1.json'","HERE/'e2b-next-TRAIN25-generation-proof-resume-20261008-v1.json'")
    ast.parse(after);new_prepare=HERE/'e2b_next_TRAIN25_prepare_resume_20261008_v1.py';assert not new_prepare.exists();pending.append((new_prepare,after))
    for path,source in pending:
        with path.open('x') as f:f.write(source)
    for d in deltas:d['new_source']=ref(d.pop('new_source_path'))
    proof=HERE/'e2b-next-TRAIN25-generation-proof-resume-20261008-v1.json'
    value=dict(status='PASS',source=ref(__file__),sealed_prespec=ref(prespec),actual_reset_evidence=ref(reset_path),actual_reset_receipt=ref(receipt_path),actual_prior23_strict_C0=ref(prior_path),
        qualified_facade_metadata_inverses=deltas,qualified_preparer=ref(old_prepare),new_preparer=ref(new_prepare),
        original_one_actor_K6_policy_seeds_q_grader_limits_unchanged=True,target_exit_role_and_phase_guard_unchanged=True,selected25_outcomes_read=False,snapshot_extraction_or_payload_hash_repeated=False,
        GPU_HTTP_Docker_framework_calls=0,CPU=dict(core=44,math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    with proof.open('x') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status='TRAIN25_FACADES_SEALED',proof=ref(proof),preparer=ref(new_prepare),seconds=time.monotonic()-began)))


if __name__=='__main__':main()
