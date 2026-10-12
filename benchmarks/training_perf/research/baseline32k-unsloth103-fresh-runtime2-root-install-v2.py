"""Install the same103 lock with corrected declared setup metadata; default off."""
import argparse,ast,hashlib
from pathlib import Path
prior=__import__('baseline32k-unsloth103-fresh-runtime2-root-install-v1')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='fce15557441b3a27cd74981402705349758b3b69a1f6834073b51a81067ad999'
HERE=prior.HERE
RECEIPT=HERE/'baseline32k-unsloth103-fresh-runtime2-root-install-actual-v2.json'
INTENT=HERE/'baseline32k-unsloth103-fresh-runtime2-root-install-intent-v2.json'
_pairs=[("HERE/'baseline32k-unsloth103-fresh-runtime2-root-proposal-v1.json'", "HERE/'baseline32k-unsloth103-fresh-runtime2-root-proposal-v2.json'"), ('d813b132dd3e9c75b474e5c8e6cc0ec7f83eb13bc7c1d45019d4822dcbe5f6ea', 'e0a12781af9097b406aab1663e17115ee645cb3d1f06ee8888dd21d3323c401e'), ("assert sha(LOCK) == runtime['lock_SHA256'] == NEW_LOCK_SHA", "assert proposal['bounds']['keeper_CPU'] == 40\n    assert proposal['evidence']['exact_lock']['path'] == str(LOCK)\n    assert proposal['evidence']['exact_lock']['sha256'] == sha(LOCK) == runtime['lock_SHA256'] == NEW_LOCK_SHA\n    declared = proposal['concrete_preparation_commands_not_executed']\n    assert declared['exact_hash_pinned_sync'] == ['docker','exec',KEEPER,*_sync]\n    assert declared['metadata_only_check'] == ['docker','exec',KEEPER,*_check]"), ('fresh103-runtime2-v1', 'fresh103-runtime2-v2')]
_original=prior._changed
_changed=_original
for before,after in _pairs:
    assert before in _changed
    _changed=_changed.replace(before,after)
_inverse=_changed
for before,after in reversed(_pairs):_inverse=_inverse.replace(after,before)
assert _inverse==_original
_scope=dict(prior._scope,__file__=__file__,RECEIPT=RECEIPT,INTENT=INTENT,_sync=prior._sync,_check=prior._check)
exec(compile(ast.parse(_changed),__file__+':metadata_v2','exec'),_scope)
run=_scope['run']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"GPU_DSO_Docker_calls":0,"source_inverse":true}')
