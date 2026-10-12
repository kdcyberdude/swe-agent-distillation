"""Fresh CPU-only keeper3/volume2; exact original setup except metadata routes."""
import argparse,ast,hashlib,inspect
from pathlib import Path
prior=__import__('baseline32k-unsloth-persistent-runtime-v1')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='41478c63e2c973400edc75ffe2dfa47f49d88cc9ae188804d2af1bbe07f8ae0d'
HERE=prior.HERE
PROPOSAL=HERE/'baseline32k-unsloth-persistent-container-proposal-v4.json'
RECEIPT=HERE/'baseline32k-unsloth-persistent-runtime-v4.json'
INTENT=HERE/'baseline32k-unsloth-persistent-runtime-intent-v4.json'
VOLUME='gemma-swe-unsloth-env12-v2'
KEEPER='gemma-swe-unsloth-cpu-reference-v3'
LABEL='gemma-swe.unsloth-owner=baseline32k-persistent-runtime-v4'
_original=inspect.getsource(prior.run)
_pairs=[('5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230','2403d8a539d1e1829908a7bd3bd64c338ee31523f4bc79af1a899f7ac94bc8df'),
 ('keeper_lifetime_seconds=10800','keeper_lifetime_seconds=21600'),
 ('keeper_CPU=44','keeper_CPU=41'),("config['CpusetCpus'] == '44'","config['CpusetCpus'] == '41'")]
_changed=_original
for before,after in _pairs:
    assert _changed.count(before)==1
    _changed=_changed.replace(before,after)
_inverse=_changed
for before,after in reversed(_pairs):_inverse=_inverse.replace(after,before)
assert _inverse==_original
_scope=dict(vars(prior),__file__=__file__,PROPOSAL=PROPOSAL,RECEIPT=RECEIPT,INTENT=INTENT,VOLUME=VOLUME,KEEPER=KEEPER,LABEL=LABEL)
exec(compile(ast.parse(_changed),__file__+':fresh_metadata_routes','exec'),_scope)
run=_scope['run']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"Docker_calls":0,"GPU_calls":0,"whole_setup_source_inverse":true}')
