"""Materialize the qualified generic Rich recipe after the held exact reset passes."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: {'path':str(Path(p).absolute()),'sha256':sha(p)}


def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def main():
    assert sorted(os.sched_getaffinity(0))==[47] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(55)
    began=time.monotonic()
    prespec=HERE/'e2b-next-TRAIN19-independent-selection-resume-20261008-prespec-v1.json'
    assert sha(prespec)=='61325dad858fb5b2c638b66fdb186b7239d6c6b35ffb5e959331f1b2ed3804ad'
    spec=read(prespec)
    reset_path=HERE/'e2b-next-TRAIN19-snapshot-reset-evidence-resume-20261008-v1.json'
    reset=read(reset_path)
    assert reset['status']=='EXACT_UPSTREAM_TREE_FRESH_RESET_PASS' and reset['task_number']==19 and reset['task_id']=='rich_4070'
    assert reset['reset']['base_commit']==spec['dataset_row']['base_commit'] and reset['reset']['fresh_index_worktree_clean'] is True
    upstream=Path(reset['primary_upstream']['path'])
    assert sha(upstream)==reset['primary_upstream']['sha256'] and read(upstream)['tree']['sha']==reset['reset']['snapshot_tree']
    qualified=read(HERE/'e2b-next-TRAIN15-resume-20261008-preparation-v1.json')
    outputs=[];deltas=[]
    for kind in ('group','episode','collector','readout','image_alias'):
        old=HERE/('e2b_next_TRAIN15_'+kind+'_resume_20261008.py')
        assert qualified['source_sha256'][str(old)]==sha(old)
        before=old.read_text()
        pairs=[('TRAIN15','TRAIN19'),('task15','task19'),('rich_3942','rich_4070')]
        if kind=='group':pairs += [("spec['task_number'] == 15","spec['task_number'] == 19")]
        if kind=='readout':pairs += [("'task_number':15","'task_number':19")]
        if kind in ('group','episode'):
            constants={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(before).body
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
            values={'PRESPEC_SHA':sha(prespec),'RESET_SHA':sha(reset_path),'SNAPSHOT_SHA':reset['snapshot']['sha256']} if kind=='group' else {
                'UPSTREAM_SHA':sha(upstream),'BASE':reset['reset']['base_commit'],'HEAD':reset['reset']['snapshot_head'],
                'TREE':reset['reset']['snapshot_tree'],'SNAPSHOT_SHA':reset['snapshot']['sha256']}
            pairs += [(constants[key],value) for key,value in values.items()]
        after=before
        for old_literal,new_literal in pairs:after=after.replace(old_literal,new_literal)
        recovered=after
        for old_literal,new_literal in reversed(pairs):recovered=recovered.replace(new_literal,old_literal)
        assert recovered==before and 'import e2b_next_TRAIN8' not in after
        ast.parse(after)
        outputs.append((HERE/('e2b_next_TRAIN19_'+kind+'_resume_20261008.py'),after))
        deltas.append({'qualified_source':ref(old),'literal_bindings':pairs,'whole_source_inverse_exact':True})
    preparation=(HERE/'e2b_next_TRAIN15_prepare_resume_20261008.py').read_text()
    for old_literal,new_literal in [('TRAIN15','TRAIN19'),('task15','task19'),('rich_3942','rich_4070'),
        ("spec['task_number'] == 15","spec['task_number'] == 19"),("'task_number':15","'task_number':19"),
        ('RICH3942','RICH4070'),('canonical13','canonical19')]:
        preparation=preparation.replace(old_literal,new_literal)
    needle='group.PRESPEC, group.RESET,'
    assert preparation.count(needle)==1
    preparation=preparation.replace(needle,"group.PRESPEC, group.RESET, HERE/'e2b_next_TRAIN19_generate_resume_20261008.py', HERE/'e2b-next-TRAIN19-generation-proof-resume-20261008-v1.json', HERE/'e2b-next-TRAIN19-reset-source-proof-resume-20261008-v1.json', HERE/'e2b-next-TRAIN19-reset-preparation-resume-20261008-v1.json', HERE/'e2b-next-TRAIN17-readout-resume-20261008-result-v1.json', HERE/'e2b-next-TRAIN17-readout-resume-20261008-admitted-plan-v1.json',")
    ast.parse(preparation)
    outputs.append((HERE/'e2b_next_TRAIN19_prepare_resume_20261008.py',preparation))
    assert not any(path.exists() for path,_ in outputs)
    for path,source in outputs:
        with path.open('x') as stream:stream.write(source)
    proof=HERE/'e2b-next-TRAIN19-generation-proof-resume-20261008-v1.json'
    write(proof,{'schema':'original_generic_Rich_TRAIN19_metadata_only_generation_proof_v1','status':'PASS',
        'source':ref(__file__),'sealed_selection':ref(prespec),'earned_reset':ref(reset_path),'facade_exact_inverses':deltas,
        'new_sources':[ref(path) for path,_ in outputs],'task19_outcomes_read':False,
        'qualified_Rich_recipe_bootstrap_and_grader_unchanged':True,'task8_classifier_carried':False,
        'large_snapshot_hash_or_extraction_repeated':False,'GPU_Docker_framework_network_calls':0,
        'CPU':{'affinity':[47],'AS_RSS_bytes':128*2**20,'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-began}})
    signal.alarm(0);print(json.dumps({'status':'HELD_TRAIN19_SOURCES_GENERATED','proof':ref(proof),'prepare':ref(outputs[-1][0])}))


if __name__=='__main__':main()
