"""Same103hashlocked dependency install in a new bounded CPU environment."""
import argparse,ast,hashlib,json,os
from pathlib import Path
prior=__import__('baseline32k-unsloth-large-package-install-v2')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='02e661a32c87b1ffdbe9a5ce0183c5433a641c09b6d59aa286f3e2db0a7f415b'
HERE=prior.HERE
KEEPER='gemma-swe-unsloth-cpu-baseline103-v2'
LOCK=HERE/'baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt'
NEW_LOCK_SHA='3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890'
RECEIPT=HERE/'baseline32k-unsloth103-fresh-runtime2-root-install-actual-v1.json'
INTENT=HERE/'baseline32k-unsloth103-fresh-runtime2-root-install-intent-v1.json'
INGRESS_SHA=NEW_LOCK_SHA
_pairs=[("HERE/(PREFIX+'persistent-container-proposal-v1.json')", "HERE/'baseline32k-unsloth103-fresh-runtime2-root-proposal-v1.json'"), ('029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382', 'd813b132dd3e9c75b474e5c8e6cc0ec7f83eb13bc7c1d45019d4822dcbe5f6ea'), ("HERE/(PREFIX+'persistent-runtime-v1.json')", "HERE/'baseline32k-unsloth103-fresh-runtime2-root-actual-v1.json'"), ('baseline32k-unsloth-large-persistent-runtime-v1', 'baseline32k-unsloth103-fresh-runtime2-v1'), ("assert sha(manifest['lock']['path']) == runtime['lock_SHA256']", "assert sha(LOCK) == runtime['lock_SHA256'] == NEW_LOCK_SHA"), ("config['CpusetCpus'] == '41'", "config['CpusetCpus'] == '40'"), ('CPU=41,controller_CPU=46', 'CPU=40,controller_CPU=46'), ('CPU41 installer', 'CPU40 installer'), ('os.sched_getaffinity(0)=={41}', 'os.sched_getaffinity(0)=={40}'), ("+name+'-large103-v2.log'", "+name+'-fresh103-runtime2-v1.log'"), ('install-large103-process-group-v2.pid', 'install-fresh103-runtime2-v1.pid')]
_sync=['/tool/uv', 'pip', 'sync', '--python', '/env/venv/bin/python', '--require-hashes', '--only-binary', ':all:', '--strict', '--default-index', 'https://pypi.org/simple', '--no-cache', '--link-mode', 'copy', '/input/requirements.lock.txt']
_check=['/tool/uv', 'pip', 'check', '--python', '/env/venv/bin/python']
def stage_ingress():
    assert hashlib.sha256(LOCK.read_bytes()).hexdigest()==NEW_LOCK_SHA
    return dict(exact_hash_pinned_sync=['docker','exec',KEEPER,*_sync],metadata_only_check=['docker','exec',KEEPER,*_check])
_original=prior._run_changed
_changed=_original
for before,after in _pairs:
    assert before in _changed
    _changed=_changed.replace(before,after)
_inverse=_changed
for before,after in reversed(_pairs):_inverse=_inverse.replace(after,before)
assert _inverse==_original
_scope=dict(prior._run_scope,__file__=__file__,KEEPER=KEEPER,RECEIPT=RECEIPT,INTENT=INTENT,stage_ingress=stage_ingress,LOCK=LOCK,NEW_LOCK_SHA=NEW_LOCK_SHA,INGRESS_SHA=INGRESS_SHA)
exec(compile(ast.parse(_changed),__file__+':fresh2_install_metadata_routes','exec'),_scope)
run=_scope['run']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"GPU_DSO_Docker_calls":0,"source_inverse":true}')
