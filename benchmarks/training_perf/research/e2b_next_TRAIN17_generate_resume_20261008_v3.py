"""Materialize held TRAIN17 bindings only after the exact reset evidence exists."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: {'path': str(Path(p).absolute()), 'sha256': sha(p)}


def write(path, value):
    if path.exists():
        assert read(path) == value
        return
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    assert sorted(os.sched_getaffinity(0)) == [47] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20)); signal.alarm(55)
    prespec = HERE/'e2b-next-TRAIN17-independent-selection-resume-20261008-conditional-prespec-v1.json'
    assert sha(prespec) == 'b8da7c172eb22005d2ff7f456c6c11bea81e0efc69952aea58594512cabef57a'
    spec = read(prespec)
    reset_path = HERE/'e2b-next-TRAIN17-snapshot-reset-evidence-resume-20261008-v1.json'
    reset = read(reset_path)
    assert reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number'] == 17 and reset['task_id'] == spec['instance_id'] == 'requests_7205'
    assert reset['reset']['base_commit'] == spec['dataset_row']['base_commit'] and reset['reset']['fresh_index_worktree_clean'] is True
    upstream = Path(reset['primary_upstream']['path'])
    assert sha(upstream) == reset['primary_upstream']['sha256'] and read(upstream)['tree']['sha'] == reset['reset']['snapshot_tree']
    previous = HERE/'e2b-next-TRAIN15-readout-resume-20261008-result-v1.json'
    actual = read(previous)
    assert actual['task_number'] == 15 and actual['task_id'] == 'rich_3942' and actual['all6_qualified'] is True
    assert actual['completed_indices'] == list(range(6)) and actual['pending_indices'] == [] and actual['actual_real_rewards'] == [0.]*6
    assert actual['original_zero_variance_skip_required'] is True and actual['optimizer_updates'] is None
    oldprep = read(HERE/'e2b-next-TRAIN15-resume-20261008-preparation-v1.json')
    assert set(oldprep['packet']['identity']) - set(actual['common_policy']) == {'actor_alias','actor_uuid','actor_worker_pid','adapter_id'}
    assert all(oldprep['packet']['identity'][k] == v for k,v in actual['common_policy'].items())
    eligibility = HERE/'e2b-next-TRAIN17-earned-predecessor-resume-20261008-v1.json'
    write(eligibility, {'schema':'original_TRAIN15_actual_uniform_skip_prerequisite_for_sealed_TRAIN17_v1',
        'sealed_conditional_selection':ref(prespec), 'actual_strict_readout':ref(previous),
        'all6_qualified':True, 'rewards':[0.]*6, 'original_zero_variance_skip_required':True,
        'optimizer_updates':None, 'common_initial_policy':actual['common_policy'],
        'records_carried_into_new_group':False, 'task17_outcomes_read':False})
    deltas = []
    for kind in ('group','episode','collector','readout','image_alias'):
        old = HERE/('e2b_next_TRAIN15_'+kind+'_resume_20261008.py')
        new = HERE/('e2b_next_TRAIN17_'+kind+'_resume_20261008.py')
        before = old.read_text()
        pairs = [('TRAIN15','TRAIN17'),('task15','task17'),('rich_3942','requests_7205')]
        if kind=='group':
            pairs += [('TRAIN17-independent-selection-resume-20261008-prespec-v1.json', prespec.name),
                ("spec['task_number'] == 15", "spec['task_number'] == 17")]
        if kind=='readout': pairs += [("'task_number':15", "'task_number':17")]
        if kind in ('group','episode'):
            literals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(before).body
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
            values = {'PRESPEC_SHA':sha(prespec),'RESET_SHA':sha(reset_path),'SNAPSHOT_SHA':reset['snapshot']['sha256']} if kind=='group' else {
                'UPSTREAM_SHA':sha(upstream),'BASE':reset['reset']['base_commit'],'HEAD':reset['reset']['snapshot_head'],
                'TREE':reset['reset']['snapshot_tree'],'SNAPSHOT_SHA':reset['snapshot']['sha256']}
            pairs += [(literals[k],v) for k,v in values.items()]
        after = before
        for a,b in pairs: after = after.replace(a,b)
        inverse = after
        for a,b in reversed(pairs): inverse = inverse.replace(b,a)
        assert inverse == before and 'import e2b_next_TRAIN8' not in after
        ast.parse(after)
        if new.exists(): assert new.read_text() == after
        else:
            with new.open('x') as stream: stream.write(after)
        deltas.append({'prior':ref(old),'new':ref(new),'literal_bindings':pairs,'inverse_exact':True})
    old = HERE/'e2b_next_TRAIN15_prepare_resume_20261008.py'
    source = old.read_text().replace('TRAIN15','TRAIN17').replace('task15','task17').replace('rich_3942','requests_7205').replace("'task_number':15", "'task_number':17")
    source = source.replace("group.PRESPEC, group.RESET,", "group.PRESPEC, group.RESET, HERE/'e2b-next-TRAIN17-earned-predecessor-resume-20261008-v1.json', HERE/'e2b-next-TRAIN15-readout-resume-20261008-result-v1.json', HERE/'e2b-next-TRAIN15-readout-resume-20261008-admitted-plan-v1.json', HERE/'e2b-next-TRAIN15-readout-resume-20261008-root-source-admission-v1.json', HERE/'e2b_next_TRAIN17_generate_resume_20261008.py', HERE/'e2b_next_TRAIN17_generate_resume_20261008_v2.py', HERE/'e2b_next_TRAIN17_generate_resume_20261008_v3.py', HERE/'e2b-next-TRAIN17-generation-failure-resume-20261008-v2.json', HERE/'e2b-next-TRAIN17-generation-failure-resume-20261008-v1.json', HERE/'e2b-next-TRAIN17-generation-proof-resume-20261008-v1.json',")
    source = source.replace("('TRAIN13','TRAIN17'),('task13','task17'),('fastapi_14986','requests_7205')", "('TRAIN13','TRAIN17'),('task13','task17'),('fastapi_14986','requests_7205'),('TRAIN17-independent-selection-resume-20261008-prespec-v1.json','TRAIN17-independent-selection-resume-20261008-conditional-prespec-v1.json')")
    source = source.replace("spec['task_number'] == 15", "spec['task_number'] == 17").replace("'task_number':15", "'task_number':17")
    source = source.replace("task_number':15", "task_number':17").replace("task_number': 15", "task_number': 17")
    source = source.replace("cycle_id='E2BTRAIN17_RICH3942_OCT08_GROUP0'", "cycle_id='E2BTRAIN17_REQUESTS7205_OCT08_GROUP0'")
    source = source.replace("spec['previous_complete_original_group']", "ref(HERE/'e2b-next-TRAIN17-earned-predecessor-resume-20261008-v1.json')")
    start = source.index("        check('original_Rich_bootstrap_attrs_and_era_Pygments_wheel'")
    end = source.index("        runner.start_workspace =", start)
    source = source[:start] + "        check('original_requests_bootstrap_pinned_fixture_route', any('pytest-httpbin==2.1.0' in args and 'httpbin==0.10.4' in args for args in commands))\n        check('original_requests_bootstrap_no_FastAPI_route', not any('/sandbox/pin_fastapi.py' in args for args in commands))\n" + source[end:]
    source = source.replace("'original_Rich_grader_network_none_binary_pytest_route'", "'original_requests_grader_network_none_binary_pytest_route'")
    source = source.replace('Rich','requests').replace('canonical13','canonical17')
    ast.parse(source)
    target = HERE/'e2b_next_TRAIN17_prepare_resume_20261008.py'
    with target.open('x') as stream: stream.write(source)
    proof = HERE/'e2b-next-TRAIN17-generation-proof-resume-20261008-v1.json'
    write(proof, {'schema':'held_TRAIN17_metadata_generation_source_proof_v1','status':'PASS',
        'source':ref(__file__),'sealed_selection':ref(prespec),'earned_reset':ref(reset_path),'earned_predecessor':ref(eligibility),
        'metadata_only_exact_inverses':deltas,'preparation_source':ref(target),'task17_outcomes_read':False,
        'snapshot_hash_or_extraction_repeated':False,'GPU_Docker_network_framework_calls':0,
        'CPU':{'affinity':[47],'AS_bytes':128*2**20,'actual_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}})
    signal.alarm(0)
    print(json.dumps({'status':'HELD_TRAIN17_SOURCES_GENERATED','source_proof':ref(proof),'prepare_source':ref(target)}))


if __name__=='__main__': main()
