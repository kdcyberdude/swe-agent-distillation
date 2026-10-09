"""Materialize TRAIN27 metadata facades only after actual bounded reset C0."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import time

HERE=Path(__file__).resolve().parent
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(path):return dict(path=str(Path(path).absolute()),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')

def unhook(source):
    from e2b_next_TRAIN25_generate_resume_20261008_v1 import unhook as old
    return old(source.replace('task27-qualified-summary-original-image','task25-qualified-summary-original-image')).replace('task25-qualified-summary-original-image','task27-qualified-summary-original-image')


def metadata_pairs(before):
    pairs=[('TRAIN25','TRAIN27'),('task25','task27'),('fastapi_14361','fastapi_14306'),('FASTAPI14361','FASTAPI14306'),("spec['task_number'] == 25","spec['task_number'] == 27"),("'task_number':25","'task_number':27")]
    after=before
    for a,b in pairs:after=after.replace(a,b)
    dates=[]
    for pattern in (r'e2b_next_TRAIN27_\w+_resume_20261008',r'e2b-next-TRAIN27-[\w-]*resume-20261008'):
        for value in sorted(set(re.findall(pattern,after))):dates.append((value,value.replace('20261008','20261009')))
    pairs.extend(dates)
    return pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reset-sha',required=True);parser.add_argument('--receipt-sha',required=True);args=parser.parse_args()
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20))
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Allocated source CPU45/empty CUDA required')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One math thread required')
    prespec=HERE/'e2b-next-TRAIN27-independent-selection-resume-20261009-prespec-v1.json'
    require(sha(prespec)=='bec39542abdc4ac2c27937db708c3458fde35095c7f9f74252b09aeaa2cb551f','Sealed selection changed')
    reset_path=HERE/'e2b-next-TRAIN27-snapshot-reset-evidence-resume-20261009-v1.json'
    receipt_path=HERE/'e2b-next-TRAIN27-root-reset-runner-receipt-resume-20261009-v1.json'
    require(sha(reset_path)==args.reset_sha and sha(receipt_path)==args.receipt_sha,'Typed actual reset/receipt binding changed')
    reset,receipt=read(reset_path),read(receipt_path)
    require(reset['status']=='EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number']==27 and reset['task_id']=='fastapi_14306' and reset['temporary_removed_after_exit'],'Actual original fresh reset required')
    require(receipt['exit_code']==0 and receipt['resource_violation'] is None and receipt['CPU45_allocation_released'] and receipt['reset_result']==ref(reset_path),'Actual bounded reset C0/CPU45 cleanup receipt required')
    prior_path=HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json'
    require(sha(prior_path)=='13bf18019174e7ecddc8c1d534d773a1e333cd79d59f858aa1917bf6e1749b42','Earned prior25 changed')
    prior=read(prior_path)
    require(prior['all6_qualified'] and prior['task_number']==25 and prior['task_id']=='fastapi_14361' and prior['completed_indices']==list(range(6)) and prior['actual_real_rewards']==[0.]*6 and prior['population_reward_variance']==0 and prior['original_zero_variance_skip_required'] and prior['optimizer_updates'] is None,'Actual earned original prior25 uniform skip required')
    require(read(prespec)['previous_complete_original_group']==ref(prior_path),'Original previous-group selection binding required')
    qualified=read(HERE/'e2b-next-TRAIN25-resume-20261008-admitted-plan-v2.json')
    pending=[];deltas=[]
    for kind in ('group','episode','collector','readout','image_alias'):
        old=HERE/f'e2b_next_TRAIN25_{kind}_resume_20261008_v1.py'
        require(sha(old)==qualified['source_sha256'][str(old)],'Qualified prior25 facade changed')
        before=old.read_text();pairs=metadata_pairs(before)
        if kind in ('group','episode'):
            literals={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(before).body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Constant)}
            values=dict(PRESPEC_SHA=sha(prespec),RESET_SHA=sha(reset_path),SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind=='group' else dict(UPSTREAM_SHA=reset['primary_upstream']['sha256'],BASE=reset['reset']['base_commit'],HEAD=reset['reset']['snapshot_head'],TREE=reset['reset']['snapshot_tree'],SNAPSHOT_SHA=reset['snapshot']['sha256'])
            pairs.extend((literals[k],v) for k,v in values.items())
        after=before
        for a,b in pairs:after=after.replace(a,b)
        recovered=after
        for a,b in reversed(pairs):recovered=recovered.replace(b,a)
        require(recovered==before,'Whole facade metadata-only exact inverse required: '+kind);ast.parse(after)
        new=HERE/f'e2b_next_TRAIN27_{kind}_resume_20261009_v1.py'
        require(not new.exists(),'New facade collision: '+str(new));pending.append((new,after));deltas.append(dict(qualified_source=ref(old),new_source_path=str(new),metadata_bindings=pairs,inverse_exact=True))
    for path,source in pending:
        with path.open('x') as stream:stream.write(source)
    for delta in deltas:delta['new_source']=ref(delta.pop('new_source_path'))
    proof=HERE/'e2b-next-TRAIN27-generation-source-proof-resume-20261009-v1.json'
    write(proof,dict(status='TRAIN27_METADATA_FACADES_AFTER_ACTUAL_RESET_PASS',source=ref(__file__),sealed_prespec=ref(prespec),actual_reset=ref(reset_path),actual_reset_receipt=ref(receipt_path),actual_prior25=ref(prior_path),qualified_source_facade_inverses=deltas,original_one_actor_K6_policy_q_graph_seeds_grader_limits_unchanged=True,target_exit_guard_and_original_phase_callback_unchanged=True,selected27_outcomes_read=False,snapshot_extraction_or_payload_hash_repeated=False,GPU_HTTP_Docker_framework_calls=0,CPU=dict(core=45,math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(status='TRAIN27_FACADES_SEALED',proof=ref(proof),facades=[ref(path) for path,_ in pending])))


if __name__=='__main__':main()
