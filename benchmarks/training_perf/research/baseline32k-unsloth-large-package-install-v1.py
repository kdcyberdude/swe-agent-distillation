"""Default-off exact103 rebuild; no implicit compatibility or model changes."""
import argparse,ast,hashlib,json,os
from pathlib import Path
prior=__import__('baseline32k-unsloth-package-install-v4')
assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='67c5aac081920e1b5b41dbad27ef8fb4a8aed1b78d61566fe9b5b895e019f5e9'
HERE=prior.HERE
PREFIX='baseline32k-unsloth-large-'
KEEPER='gemma-swe-unsloth-cpu-baseline103-v1'
PROPOSAL=HERE/'baseline32k-unsloth-large-persistent-container-proposal-v1.json'
PROPOSAL_SHA='029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382'
RECEIPT=HERE/'baseline32k-unsloth-large-package-install-v1.json'
INTENT=HERE/'baseline32k-unsloth-large-package-install-intent-v1.json'
EXPECTED_BOOT='a5adb866-dc27-4b75-85d1-e51646ddc9ec'

def stage_ingress():
    assert hashlib.sha256(PROPOSAL.read_bytes()).hexdigest()==PROPOSAL_SHA
    proposal=json.loads(PROPOSAL.read_text());lock=proposal['evidence']['exact_lock'];proof=proposal['evidence']['full_dependency_proof']
    assert hashlib.sha256(Path(lock['path']).read_bytes()).hexdigest()==lock['sha256']
    assert hashlib.sha256(Path(proof['path']).read_bytes()).hexdigest()==proof['sha256']
    assert json.loads(Path(proof['path']).read_text())['passed']
    return proposal['concrete_preparation_commands_not_executed']

_run_original=prior._run_changed
_run_pairs=[('persistent-container-proposal-v4.json', 'persistent-container-proposal-v1.json'), ('2403d8a539d1e1829908a7bd3bd64c338ee31523f4bc79af1a899f7ac94bc8df', '029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382'), ('persistent-runtime-v4.json', 'persistent-runtime-v1.json'), ('baseline32k-persistent-runtime-v4', 'baseline32k-unsloth-large-persistent-runtime-v1'), ("manifest_path = Path(proposal['evidence']['exact_lock_manifest']['path'])\n    assert sha(manifest_path) == proposal['evidence']['exact_lock_manifest']['sha256']\n    manifest = json.loads(manifest_path.read_text())\n    assert len(manifest['packages']) == 101 and 'vllm' not in manifest['packages']", "manifest_path = Path(proposal['evidence']['full_dependency_proof']['path'])\n    assert sha(manifest_path) == proposal['evidence']['full_dependency_proof']['sha256']\n    dependency = json.loads(manifest_path.read_text())\n    assert dependency['passed'] and dependency['selection_count']==103\n    manifest = dict(packages={x['package']:x['version'] for x in dependency['hash_artifacts']},lock=dependency['full_hash_lock'])\n    assert len(manifest['packages']) == 103 and 'vllm' not in manifest['packages']"), ('compressed_download_header_estimate_bytes=2973763523', 'compressed_download_header_estimate_bytes=2974421520'), ("+name+'-v4.log'", "+name+'-large103-v1.log'"), ('install-process-group-v4.pid', 'install-large103-process-group-v1.pid'), ('assert not RECEIPT.exists() and not INTENT.exists()', "assert not RECEIPT.exists() and not INTENT.exists()\n    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==EXPECTED_BOOT"), ('CPU41 installer; only disjoint CPU43/45 and explicitly admitted non-performance GPU correctness captures may overlap. Controlled performance jobs held until closure.', 'CPU41 installer; all GPU dispatch held, no active or pending comparison or unreconciled orphan. Root owns fresh boot/resource checks.')]
_run_changed=_run_original
for before,after in _run_pairs:
    assert before in _run_changed,before
    _run_changed=_run_changed.replace(before,after)
_run_inverse=_run_changed
for before,after in reversed(_run_pairs):_run_inverse=_run_inverse.replace(after,before)
assert _run_inverse==_run_original
_run_scope=dict(prior._run_scope,__file__=__file__,PREFIX=PREFIX,KEEPER=KEEPER,RECEIPT=RECEIPT,INTENT=INTENT,stage_ingress=stage_ingress,EXPECTED_BOOT=EXPECTED_BOOT)
exec(compile(ast.parse(_run_changed),__file__+':fresh103_sources_and_receipts','exec'),_run_scope)
run=_run_scope['run']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"GPU_calls":0,"Docker_calls":0,"package_downloads":0,"patch_applied":false,"installer_source_inverse":true}')
