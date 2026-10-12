"""Default-off corrected wheel transport; original103 versions and bounds."""
import argparse,ast,hashlib,json,os
from pathlib import Path
prior=__import__('baseline32k-unsloth-large-package-install-v1')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='c35034cc103751064988bd80a407fba54ef91c9cf3e86bd0850670a30b78374e'
HERE=prior.HERE
KEEPER=prior.KEEPER
INGRESS=HERE/'baseline32k-unsloth-large-wheel-ingress-PREP-v2.json'
INGRESS_SHA='e7bb95d44118a7462382e942d00f608a82b96a29cdbf7cd9ef038d0ea0d094a2'
NEW_LOCK_SHA='3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890'
RECEIPT=HERE/'baseline32k-unsloth-large-package-install-v2.json'
INTENT=HERE/'baseline32k-unsloth-large-package-install-intent-v2.json'
PARSER_RECEIPT=HERE/'baseline32k-unsloth-large-wheel-ingress-parser-v2.json'

def stage_ingress():
    assert prior.hashlib.sha256(INGRESS.read_bytes()).hexdigest()==INGRESS_SHA
    prep=json.loads(INGRESS.read_text())
    for key in ('retained_failure','retained_source','full_dependency_proof','original_lock','new_lock','selected_headers','xformers_original_primary_artifact_receipt','successful_original_ingress','runtime_receipt','proposal'):
        p=prep[key];raw=Path(p['path']).read_bytes()
        assert len(raw)==p['bytes'] and hashlib.sha256(raw).hexdigest()==p['sha256'],key
    assert prep['CPU_source_inverse']['passed'] and prep['preserved']['no_new_hashes']
    assert not json.loads(Path(prep['retained_failure']['path']).read_text())['passed']
    raw=Path(prep['new_lock']['path']).read_bytes()
    assert len(raw)==206795 and hashlib.sha256(raw).hexdigest()==NEW_LOCK_SHA
    code="from pathlib import Path;import hashlib,sys;p=Path('/env/receipts/requirements-large103-v2.txt');r=sys.stdin.buffer.read(206796);assert len(r)==206795 and hashlib.sha256(r).hexdigest()=='3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890';p.open('xb').write(r) if not p.exists() else None;assert hashlib.sha256(p.read_bytes()).hexdigest()=='3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890'"
    staged=prior._run_scope['subprocess'].run(['docker','exec','-i',KEEPER,'/usr/bin/python3','-c',code],input=raw,capture_output=True,timeout=10)
    assert staged.returncode==0 and not staged.stdout and not staged.stderr
    proposal=json.loads(Path(prep['proposal']['path']).read_text())
    return dict(exact_hash_pinned_sync=['docker','exec',KEEPER,*prep['proposed_in_container_sync']],metadata_only_check=proposal['concrete_preparation_commands_not_executed']['metadata_only_check'])

_run_original=prior._run_changed
_run_pairs=[("+name+'-large103-v1.log'","+name+'-large103-v2.log'"),
    ('install-large103-process-group-v1.pid','install-large103-process-group-v2.pid'),
    ("lock_SHA256=runtime['lock_SHA256'],expected_packages=manifest['packages']", "mounted_input_lock_SHA256=runtime['lock_SHA256'],lock_SHA256=NEW_LOCK_SHA,ingress_SHA256=INGRESS_SHA,expected_packages=manifest['packages']")]
_run_changed=_run_original
for before,after in _run_pairs:
    assert before in _run_changed,before
    _run_changed=_run_changed.replace(before,after)
_run_inverse=_run_changed
for before,after in reversed(_run_pairs):_run_inverse=_run_inverse.replace(after,before)
assert _run_inverse==_run_original
_run_scope=dict(prior._run_scope,__file__=__file__,RECEIPT=RECEIPT,INTENT=INTENT,stage_ingress=stage_ingress,NEW_LOCK_SHA=NEW_LOCK_SHA,INGRESS_SHA=INGRESS_SHA)
exec(compile(ast.parse(_run_changed),__file__+':exact_direct_wheel_ingress_and_receipts','exec'),_run_scope)
run=_run_scope['run']

def check_ingress():
    """Root-only bounded offline parser screen; no installation or network."""
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not PARSER_RECEIPT.exists()
    commands=stage_ingress();argv=commands['exact_hash_pinned_sync']
    argv[-1:-1]=['--offline','--dry-run']
    result=prior._run_scope['subprocess'].run(argv,text=True,capture_output=True,timeout=20)
    assert len(result.stdout)+len(result.stderr)<=4*2**20
    report=dict(source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),ingress_SHA256=INGRESS_SHA,lock_SHA256=NEW_LOCK_SHA,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,archive_hash_conflict='Conflicting archive URL hashes' in result.stderr,offline=True,dry_run=True,packages_installed=0,GPU_calls=0,scope='Offline parser/resolver only; missing cached archives or metadata remain unknown, not installed or ABI evidence.')
    prior._run_scope['write'](PARSER_RECEIPT,report)
    print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true');mode.add_argument('--check-ingress',action='store_true');args=parser.parse_args()
    if args.run:raise SystemExit(run())
    if args.check_ingress:check_ingress()
    else:print('{"default_off":true,"installer_source_inverse":true,"GPU_calls":0,"Docker_calls":0,"package_downloads":0,"patch_applied":false}')
