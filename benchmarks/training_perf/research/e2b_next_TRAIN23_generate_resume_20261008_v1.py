"""Generate next original TRAIN23 metadata facades after earned exact reset."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref=lambda p:dict(path=str(Path(p).absolute()),sha256=sha(p))
TARGET=HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1.py'

OLD_RETURN="""    exec(compile(module_source()[0], str(ORIGINAL)+':task23-qualified-summary-original-image', 'exec'), scope)
    return types.SimpleNamespace(**scope)"""
NEW_RETURN="""    exec(compile(module_source()[0], str(ORIGINAL)+':task23-qualified-summary-original-image', 'exec'), scope)
    import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as target_exit
    require(sha(target_exit.__file__) == TARGET_EXIT_SHA, 'Earned target-exit guard source changed')
    parent_factory=scope['prepared']
    def guarded_parent():
        runtime=parent_factory();namespace=runtime.main.__globals__
        require(runtime.Parent.gate.__globals__ is namespace and '_resume_check_thread' in namespace
            and '_resume_bind_roles' in namespace, 'Original private phase/thread role namespace changed')
        namespace['_resume_bind_roles']=target_exit.bind_roles
        return runtime
    scope['prepared']=guarded_parent
    return types.SimpleNamespace(**scope)"""


def unhook(source):
    line="TARGET_EXIT_SHA = '"+sha(TARGET)+"'\n"
    assert source.count(line)==1 and source.count(NEW_RETURN)==1
    return source.replace(line,'').replace(NEW_RETURN,OLD_RETURN)


def pairs_for(kind,before,reset,prespec):
    pairs=[('TRAIN20','TRAIN23'),('task20','task23'),('rich_3777','fastapi_15023')]
    if kind=='group':pairs += [("spec['task_number'] == 20","spec['task_number'] == 23")]
    if kind=='readout':pairs += [("'task_number':20","'task_number':23")]
    if kind in ('group','episode'):
        values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(before).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
        new=dict(PRESPEC_SHA=sha(prespec),RESET_SHA=sha(HERE/'e2b-next-TRAIN23-snapshot-reset-evidence-resume-20261008-v1.json'),SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind=='group' else dict(UPSTREAM_SHA=reset['primary_upstream']['sha256'],BASE=reset['reset']['base_commit'],HEAD=reset['reset']['snapshot_head'],TREE=reset['reset']['snapshot_tree'],SNAPSHOT_SHA=reset['snapshot']['sha256'])
        pairs += [(values[k],v) for k,v in new.items()]
    for module in ('group','episode','collector','readout','image_alias'):
        pairs += [('e2b_next_TRAIN23_'+module+'_resume_20261008_v2','e2b_next_TRAIN23_'+module+'_resume_20261008_v1')]
    return pairs


def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    prespec=HERE/'e2b-next-TRAIN23-independent-selection-resume-20261008-prespec-v1.json';assert sha(prespec)=='ccc1cc2ee1cb9582c5a253a4dd2dd24251865f6cd8da76e385934b3304e43251'
    reset_path=HERE/'e2b-next-TRAIN23-snapshot-reset-evidence-resume-20261008-v1.json';assert sha(reset_path)=='889b79d026daf91d04eb19bb561a9273b277da570217a53916f1367c5a169882'
    reset=read(reset_path);assert reset['status']=='EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number']==23 and reset['task_id']=='fastapi_15023'
    prior_path=HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json';assert sha(prior_path)=='ed71d03a3cfc31140d0a41a411dbc235f646bd765632e0db42f24349f9ed3ad4'
    prior=read(prior_path);assert prior['all6_qualified'] is True and prior['task_number']==20 and prior['task_id']=='rich_3777' and prior['actual_real_rewards']==[0.]*6 and prior['population_reward_variance']==0 and prior['original_zero_variance_skip_required'] is True and prior['optimizer_updates'] is None
    qualified=read(HERE/'e2b-next-TRAIN20-resume-20261008-preparation-v2.json');deltas=[]
    for kind in ('group','episode','collector','readout','image_alias'):
        old=HERE/('e2b_next_TRAIN20_'+kind+'_resume_20261008_v2.py');assert sha(old)==qualified['source_sha256'][str(old)]
        before=old.read_text();pairs=pairs_for(kind,before,reset,prespec);after=before
        for a,b in pairs:after=after.replace(a,b)
        recovered=after
        for a,b in reversed(pairs):recovered=recovered.replace(b,a)
        assert recovered==before
        if kind=='collector':
            assert after.count(OLD_RETURN)==1
            after=after.replace('HERE = Path(__file__).resolve().parent\n','HERE = Path(__file__).resolve().parent\n'+"TARGET_EXIT_SHA = '"+sha(TARGET)+"'\n").replace(OLD_RETURN,NEW_RETURN)
            assert unhook(after)==before_transform(before,pairs)
        ast.parse(after);output=HERE/('e2b_next_TRAIN23_'+kind+'_resume_20261008_v1.py')
        with output.open('x') as f:f.write(after)
        deltas.append(dict(original_source=ref(old),new_source=ref(output),literal_bindings=pairs,metadata_inverse_exact=True,target_exit_role_only_seam=kind=='collector'))
    proof=HERE/'e2b-next-TRAIN23-generation-proof-resume-20261008-v1.json'
    x=dict(status='PASS',source=ref(__file__),sealed_prespec=ref(prespec),earned_reset=ref(reset_path),actual_prior20_strict_C0=ref(prior_path),facade_exact_inverses=deltas,target_exit_guard=ref(TARGET),original_recipe_arithmetic_K6_one_actor_unchanged=True,task23_outcomes_read=False,snapshot_hash_or_extraction_repeated=False,GPU_HTTP_Docker_framework_calls=0,CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    with proof.open('x') as f:json.dump(x,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status='TRAIN23_FACADES_SEALED',proof=ref(proof),seconds=time.monotonic()-began)))


def before_transform(source,pairs):
    for a,b in pairs:source=source.replace(a,b)
    return source


if __name__=='__main__':main()
