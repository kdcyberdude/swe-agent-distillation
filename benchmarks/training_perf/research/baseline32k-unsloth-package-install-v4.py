"""Fresh keeper3 installer; original101 wheel transport and metadata-only repair."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

prior=__import__('baseline32k-unsloth-package-install-v3')
HERE=prior.HERE
KEEPER='gemma-swe-unsloth-cpu-reference-v3'
PROPOSAL=HERE/'baseline32k-unsloth-persistent-container-proposal-v4.json'
PROPOSAL_SHA='2403d8a539d1e1829908a7bd3bd64c338ee31523f4bc79af1a899f7ac94bc8df'
RUNTIME=HERE/'baseline32k-unsloth-persistent-runtime-v4.json'
RECEIPT=HERE/'baseline32k-unsloth-package-install-v4.json'
INTENT=HERE/'baseline32k-unsloth-package-install-intent-v4.json'
COMPAT_RECEIPT=HERE/'baseline32k-unsloth-TRL028-import-compat-actual-v4.json'
COMPAT_SOURCE=HERE/'baseline32k-unsloth-TRL028-import-compat-v1.py'

assert hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()=='c6daa1ba1a5d25d7df637d0ec0bf0cafbbd237942b7a0485e50137bfb0df49ae'
# The staged input is still the exact selected1188 lock; only the keeper and
# proposal lookup change. No original module/global is mutated.
base=SimpleNamespace(**dict(vars(prior.base),KEEPER=KEEPER))
_stage_original=prior.revised
_stage_changed=_stage_original.replace('persistent-container-proposal-v1.json','persistent-container-proposal-v4.json')
assert _stage_changed.replace('persistent-container-proposal-v4.json','persistent-container-proposal-v1.json')==_stage_original
_stage_scope=dict(prior.stage_scope,base=base)
exec(compile(ast.parse(_stage_changed),__file__+':fresh_keeper_ingress','exec'),_stage_scope)
stage_ingress=_stage_scope['stage_ingress']

def idle_cpu_install(queue):
    assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'] and not queue['sensing_error']

_run_original=prior.run_source
_run_pairs=[
    ('persistent-container-proposal-v1.json','persistent-container-proposal-v4.json'),
    ('5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230',PROPOSAL_SHA),
    ('persistent-runtime-v1.json','persistent-runtime-v4.json'),
    ('baseline32k-persistent-runtime-v1','baseline32k-persistent-runtime-v4'),
    ("config['CpusetCpus'] == '44'","config['CpusetCpus'] == '41'"),
    ('CPU=44,controller_CPU=46','CPU=41,controller_CPU=46'),
    ('CPU44 installer','CPU41 installer'),
    ('os.sched_getaffinity(0)=={44}','os.sched_getaffinity(0)=={41}'),
    ('diagnostic_overlap(queue)','idle_cpu_install(queue)'),
    ("+name+'-v3.log'","+name+'-v4.log'"),
    ('install-process-group-v3.pid','install-process-group-v4.pid')]
_run_changed=_run_original
for before,after in _run_pairs:
    assert before in _run_changed,before
    _run_changed=_run_changed.replace(before,after)
_run_inverse=_run_changed
for before,after in reversed(_run_pairs):_run_inverse=_run_inverse.replace(after,before)
assert _run_inverse==_run_original
_run_scope=dict(prior.scope,__file__=__file__,KEEPER=KEEPER,RECEIPT=RECEIPT,INTENT=INTENT,
    stage_ingress=stage_ingress,idle_cpu_install=idle_cpu_install)
exec(compile(ast.parse(_run_changed),__file__+':fresh_receipts_and_CPU41','exec'),_run_scope)
run=_run_scope['run']

def apply_compat():
    """Apply only the already-earned bool adapter in this fresh isolated venv."""
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not COMPAT_RECEIPT.exists()
    assert hashlib.sha256(PROPOSAL.read_bytes()).hexdigest()==PROPOSAL_SHA
    runtime=json.loads(RUNTIME.read_text());installed=json.loads(RECEIPT.read_text())
    assert runtime['passed'] and installed['passed'] and installed['container_id']==runtime['container_id']
    assert installed['source_SHA256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    inspected=json.loads(subprocess.check_output(['docker','inspect',KEEPER],text=True,timeout=10))[0]
    assert inspected['Id']==runtime['container_id'] and inspected['State']['Running']
    assert inspected['Config']['Labels']['gemma-swe.unsloth-owner']=='baseline32k-persistent-runtime-v4'
    assert inspected['HostConfig']['Runtime']=='runc' and inspected['HostConfig']['CpusetCpus']=='41'
    assert not inspected['HostConfig']['DeviceRequests'] and not inspected['HostConfig']['Devices']
    raw=COMPAT_SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='bbf60137637ffd283de1d821fc0feb50db84f97c0b2856ac8010c9eca6924005'
    original=raw.decode();changed=original
    pairs=[('os.sched_getaffinity(0)=={44}','os.sched_getaffinity(0)=={41}'),
        ('TRL028-import-utils-original-v1.py','TRL028-import-utils-original-v4.py'),
        ('TRL028-import-compat-v1.json','TRL028-import-compat-v4.json'),
        ('.baseline32k-compat-v1.tmp','.baseline32k-compat-v4.tmp')]
    for before,after in pairs:
        assert changed.count(before)==1
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(pairs):inverse=inverse.replace(after,before)
    assert inverse==original
    tree=ast.parse(changed);tree.body.pop()
    code=('import resource;resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));'
        'scope={"__file__":'+repr(str(COMPAT_SOURCE))+',"__name__":"_fresh_compat4"};'
        'exec(compile('+repr(ast.unparse(tree))+','+repr(str(COMPAT_SOURCE))+',"exec"),scope);scope["apply"]()')
    argv=['docker','exec','-e','BASELINE32K_TRL028_COMPAT_ROOT_ALLOWED=1','-e','CUDA_VISIBLE_DEVICES=',
        '-e','TRL028_ORIGINAL_SOURCE_SHA256=f9ac52902fdb128dcdfddbf2167b1d3bc61e38dba1e023e0b9ad78efc4f7d62c',
        '-e','TRL028_PATCHED_SOURCE_SHA256=e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3',
        KEEPER,'/env/venv/bin/python','-B','-c',code]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=15)
    assert len(result.stdout)+len(result.stderr)<=65536
    report=dict(passed=result.returncode==0,keeper_id=runtime['container_id'],exit_code=result.returncode,
        stdout=result.stdout,stderr=result.stderr,inside_source_inverse=True,CPU=41,
        framework_GPU_calls=0,model_dataset_loads=0,network_downloads=0)
    if result.returncode==0:
        report['inside_receipt']=json.loads(result.stdout)
        assert report['inside_receipt']['patched_sha256']=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
    base.write(COMPAT_RECEIPT,report)
    print(json.dumps(report));return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true');mode.add_argument('--apply-compat',action='store_true');args=parser.parse_args()
    if args.run:raise SystemExit(run())
    if args.apply_compat:raise SystemExit(apply_compat())
    print('{"default_off":true,"installer_source_inverse":true,"GPU_calls":0,"package_downloads":0,"patch_applied":false}')
