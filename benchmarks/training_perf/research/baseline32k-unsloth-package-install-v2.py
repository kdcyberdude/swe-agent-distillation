"""Original bounded installer; exact selected wheel URLs and separate receipts."""
import ast
import inspect
from pathlib import Path

base=__import__('baseline32k-unsloth-package-install-v1')
HERE=base.HERE
INGRESS=HERE/'baseline32k-unsloth-wheel-ingress-PREP-v2.json'
EXPECTED='7c8f3cf5625cd7016cf9b29a75f1b91efd111e4e28f70f47e06e61e87ef233b5'
ALLOWED={'baseline32k-small-SFT-local32K-window-diagnostic-AD102-v1',
    'baseline32k-small-SFT-local32K-window-diagnostic-AD102-v2',
    'baseline32k-large-grpo-native-depth-window-v1',
    'baseline32k-large-grpo-learner-depth-window-v1'}


def diagnostic_overlap(queue):
    assert not queue['paused'] and not queue['orphaned_jobs']
    jobs=HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'
    for label in queue['running']+queue['pending']:
        assert label in ALLOWED
        job=base.json.loads((jobs/label/'job.json').read_text())
        assert job['kind']=='diagnostic' and job['gpus']==list(range(6)) and job['max_ram_gib']<=168


def stage_ingress():
    assert base.sha(INGRESS)==EXPECTED
    prep=base.json.loads(INGRESS.read_text())
    assert prep['transition_source_inverse']['passed'] and prep['transition_source_inverse']['all101_versions_unchanged']
    assert prep['preserved']['no_new_artifact_hashes_allowed'] and prep['preserved']['vllm_excluded']
    assert base.sha(prep['retained_failure']['path'])==prep['retained_failure']['sha256']
    raw=Path(prep['new_lock']['path']).read_bytes()
    assert len(raw)==208246 and base.hashlib.sha256(raw).hexdigest()==prep['new_lock']['sha256']
    code="from pathlib import Path;import hashlib,sys;p=Path('/env/receipts/requirements-v2.txt');r=sys.stdin.buffer.read(208247);assert len(r)==208246 and hashlib.sha256(r).hexdigest()=='c2b9e3572ae0e14361beaad166d81affd4acb2a52616b8eee0a2ba977d7b3ba4';p.open('xb').write(r);assert hashlib.sha256(p.read_bytes()).hexdigest()=='c2b9e3572ae0e14361beaad166d81affd4acb2a52616b8eee0a2ba977d7b3ba4'"
    staged=base.subprocess.run(['docker','exec','-i',base.KEEPER,'/usr/bin/python3','-c',code],
        input=raw,capture_output=True,timeout=10)
    assert staged.returncode==0 and not staged.stdout and not staged.stderr
    return dict(exact_hash_pinned_sync=['docker','exec',base.KEEPER,*prep['proposed_in_container_sync']],
        metadata_only_check=base.json.loads((HERE/'baseline32k-unsloth-persistent-container-proposal-v1.json').read_text())['concrete_preparation_commands_not_executed']['metadata_only_check'])


source=inspect.getsource(base.run)
changes=[("assert not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']",
          'diagnostic_overlap(queue)'),
    ("commands = proposal['concrete_preparation_commands_not_executed']",'commands = stage_ingress()'),
    ("+name+'.log'","+name+'-v2.log'"),
    ('install-process-group.pid','install-process-group-v2.pid')]
revised=source
for before,after in changes:
    assert before in revised;revised=revised.replace(before,after)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before)
assert inverse==source
scope=dict(vars(base),__file__=__file__,diagnostic_overlap=diagnostic_overlap,stage_ingress=stage_ingress,
    RECEIPT=HERE/'baseline32k-unsloth-package-install-v2.json',INTENT=HERE/'baseline32k-unsloth-package-install-intent-v2.json')
exec(compile(ast.parse(revised),__file__+':exact_wheel_ingress_only','exec'),scope)


if __name__=='__main__':
    parser=base.argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(scope['run']())
    print('{"default_off":true,"whole_installer_source_inverse":true,"GPU_calls":0,"package_downloads":0}')
