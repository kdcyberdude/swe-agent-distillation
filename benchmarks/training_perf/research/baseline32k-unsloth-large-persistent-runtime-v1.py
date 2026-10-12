"""Default-off new103 CPU keeper; preserve original exited environments."""
import argparse,ast,hashlib,inspect
from pathlib import Path
prior=__import__('baseline32k-unsloth-persistent-runtime-v1')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='41478c63e2c973400edc75ffe2dfa47f49d88cc9ae188804d2af1bbe07f8ae0d'
HERE=prior.HERE
PROPOSAL=HERE/'baseline32k-unsloth-large-persistent-container-proposal-v1.json'
RECEIPT=HERE/'baseline32k-unsloth-large-persistent-runtime-v1.json'
INTENT=HERE/'baseline32k-unsloth-large-persistent-runtime-intent-v1.json'
VOLUME='gemma-swe-unsloth-env103-12g-v1'
KEEPER='gemma-swe-unsloth-cpu-baseline103-v1'
LABEL='gemma-swe.unsloth-owner=baseline32k-unsloth-large-persistent-runtime-v1'
EXPECTED_BOOT='a5adb866-dc27-4b75-85d1-e51646ddc9ec'
_original=inspect.getsource(prior.run)
_pairs=[('5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230', '029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382'), ('baseline32k-unsloth-isolated-lock-v1.requirements.lock.txt', 'baseline32k-unsloth-large-baseline-full-lock-v1.requirements.lock.txt'), ('35feca9af25a874fa885f932064764df231f325bce65046ccae19c31d34d56c0', '95c98b136dbaaca86967991303c7534867d928b91dd909ac6418af07794a5189'), ('keeper_lifetime_seconds=10800', 'keeper_lifetime_seconds=21600'), ('keeper_CPU=44', 'keeper_CPU=41'), ("config['CpusetCpus'] == '44'", "config['CpusetCpus'] == '41'"), ('assert not RECEIPT.exists() and not INTENT.exists()', "assert not RECEIPT.exists() and not INTENT.exists()\n    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==EXPECTED_BOOT"), ("assert not queue['running'] and not queue['pending'] and not queue['sensing_error']", "assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'] and not queue['sensing_error']")]
_changed=_original
for before,after in _pairs:
    assert _changed.count(before)==1,before
    _changed=_changed.replace(before,after)
_inverse=_changed
for before,after in reversed(_pairs):_inverse=_inverse.replace(after,before)
assert _inverse==_original
_scope=dict(vars(prior),__file__=__file__,PROPOSAL=PROPOSAL,RECEIPT=RECEIPT,INTENT=INTENT,VOLUME=VOLUME,KEEPER=KEEPER,LABEL=LABEL,EXPECTED_BOOT=EXPECTED_BOOT)
exec(compile(ast.parse(_changed),__file__+':fresh103_metadata_routes','exec'),_scope)
run=_scope['run']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"Docker_calls":0,"GPU_calls":0,"setup_source_inverse":true}')
