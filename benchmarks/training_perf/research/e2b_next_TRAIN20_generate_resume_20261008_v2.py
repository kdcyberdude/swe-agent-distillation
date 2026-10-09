"""Correct next task metadata using qualified19 facades and actual20 reset."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: dict(path=str(Path(p).absolute()),sha256=sha(p))


def pairs_for(kind,before,reset,prespec):
    pairs = [('TRAIN19','TRAIN20'),('task19','task20'),('rich_4070','rich_3777')]
    if kind == 'group':pairs += [("spec['task_number'] == 19","spec['task_number'] == 20")]
    if kind == 'readout':pairs += [("'task_number':19","'task_number':20")]
    if kind in ('group','episode'):
        constants = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(before).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
        values = dict(PRESPEC_SHA=sha(prespec),RESET_SHA=sha(HERE/'e2b-next-TRAIN20-snapshot-reset-evidence-resume-20261008-v1.json'),SNAPSHOT_SHA=reset['snapshot']['sha256']) if kind == 'group' else dict(
            UPSTREAM_SHA=reset['primary_upstream']['sha256'],BASE=reset['reset']['base_commit'],HEAD=reset['reset']['snapshot_head'],TREE=reset['reset']['snapshot_tree'],SNAPSHOT_SHA=reset['snapshot']['sha256'])
        pairs += [(constants[key],value) for key,value in values.items()]
    for module in ('group','episode','collector','readout','image_alias'):
        pairs += [('e2b_next_TRAIN20_'+module+'_resume_20261008','e2b_next_TRAIN20_'+module+'_resume_20261008_v2')]
    return pairs


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(200*2**20,200*2**20))
    prespec = HERE/'e2b-next-TRAIN20-independent-selection-resume-20261008-prespec-v1.json'
    assert sha(prespec) == '5ea0ee81930bc4b9a7709c5c9cae2161340d7997b8f333afda5e5f27e46220ec'
    reset_path = HERE/'e2b-next-TRAIN20-snapshot-reset-evidence-resume-20261008-v1.json'
    assert sha(reset_path) == 'e510c6c043e1d8a87ff66c03df4a1271066c04240a8d41c00b5f39314fff9629'
    reset = read(reset_path)
    assert reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number'] == 20 and reset['task_id'] == 'rich_3777'
    prior_path = HERE/'e2b-next-TRAIN19-readout-resume-20261008-result-v1.json'
    assert sha(prior_path) == 'f7a003ff9301fa5335f2418a754301da2fb7b33d48ebae8113dd860561f832c5'
    prior = read(prior_path)
    assert prior['all6_qualified'] is True and prior['GPU_receipt']['exit_code'] == 0 and not prior['GPU_receipt']['timed_out']
    assert prior['task_number'] == 19 and prior['task_id'] == 'rich_4070' and prior['original_zero_variance_skip_required'] is True
    assert prior['population_reward_variance'] == 0 and prior['actual_real_rewards'] == [0.]*6 and prior['optimizer_updates'] is None
    qualified = read(HERE/'e2b-next-TRAIN19-resume-20261008-preparation-v1.json')
    deltas = []
    for kind in ('group','episode','collector','readout','image_alias'):
        old = HERE/('e2b_next_TRAIN19_'+kind+'_resume_20261008.py')
        assert sha(old) == qualified['source_sha256'][str(old)]
        before = old.read_text();pairs = pairs_for(kind,before,reset,prespec);after = before
        for a,b in pairs:after = after.replace(a,b)
        recovered = after
        for a,b in reversed(pairs):recovered = recovered.replace(b,a)
        assert recovered == before
        ast.parse(after)
        output = HERE/('e2b_next_TRAIN20_'+kind+'_resume_20261008_v2.py')
        with output.open('x') as f:f.write(after)
        deltas.append(dict(qualified_source=ref(old),new_source=ref(output),literal_bindings=pairs,whole_source_inverse_exact=True))
    proof = HERE/'e2b-next-TRAIN20-generation-proof-resume-20261008-v2.json'
    with proof.open('x') as f:json.dump(dict(status='PASS',source=ref(__file__),sealed_prespec=ref(prespec),earned_reset=ref(reset_path),
        actual_prior19_strict_C0=ref(prior_path),facade_exact_inverses=deltas,original_recipe_and_arithmetic_unchanged=True,
        task20_outcomes_read=False,snapshot_hash_or_extraction_repeated=False,GPU_HTTP_Docker_framework_calls=0,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status='CORRECT_TASK20_V2_FACADES_GENERATED',proof=ref(proof),seconds=time.monotonic()-began)))


if __name__ == '__main__':main()
