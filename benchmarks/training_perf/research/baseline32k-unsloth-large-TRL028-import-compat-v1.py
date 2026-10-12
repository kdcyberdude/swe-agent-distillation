"""Default-off original earned TRL bool adapter in the fresh103 environment."""
import argparse,ast,hashlib,json,os,subprocess
from pathlib import Path
prior=__import__('baseline32k-unsloth-package-install-v4')
HERE=prior.HERE
EXPORT=HERE.parents[2]/'benchmarks/results/training_perf/unsloth-large-package-source-v1'
KEEPER='gemma-swe-unsloth-cpu-baseline103-v1'
RECEIPT=HERE/'baseline32k-unsloth-large-TRL028-import-compat-actual-v1.json'
SOURCE=HERE/'baseline32k-unsloth-TRL028-import-compat-v1.py'
BOOT='a5adb866-dc27-4b75-85d1-e51646ddc9ec'
PINNED={
    'baseline32k-unsloth-large-persistent-container-proposal-v1.json':'029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382',
    'baseline32k-unsloth-large-persistent-runtime-v1.json':'3e658a407bd5fd287e299ea158f61eff2c4f08246cb356e894375aff13fe30b6',
    'baseline32k-unsloth-large-package-install-v2.py':'02e661a32c87b1ffdbe9a5ce0183c5433a641c09b6d59aa286f3e2db0a7f415b',
    'baseline32k-unsloth-large-package-install-v2.json':'936534fe3358c707b3fa39a41077a8d4c49d5b4193d1807930a6ccb6c0bb2461',
    'baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt':'3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890',
    'baseline32k-unsloth-large-source-export-PREP-v2.json':'9665db2f706919dc9a4fa59826e5439b17526f80d3e550ab2b9666bbd8618a05',
    'baseline32k-unsloth-TRL028-import-compat-v1.py':'bbf60137637ffd283de1d821fc0feb50db84f97c0b2856ac8010c9eca6924005'}
EXPORT_SHA='3383ec17aa1fdd4b97c3f2acaa0ec927e9c3c7cdc7877a0540340572d3ac4300'
ORIGINAL_SHA='f9ac52902fdb128dcdfddbf2167b1d3bc61e38dba1e023e0b9ad78efc4f7d62c'
PATCHED_SHA='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def represented_sources():
    for name,digest in PINNED.items():assert sha(HERE/name)==digest,name
    assert sha(EXPORT/'manifest.json')==EXPORT_SHA
    manifest=json.loads((EXPORT/'manifest.json').read_text())
    assert not manifest['missing'] and manifest['boot_id']==BOOT
    assert manifest['install_receipt_sha256']==PINNED['baseline32k-unsloth-large-package-install-v2.json']
    for item in manifest['files']:
        path=EXPORT/item['relative_path'];assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256']
    assert sha(EXPORT/'trl/import_utils.py')==ORIGINAL_SHA
    original=SOURCE.read_text();changed=original
    pairs=[("os.sched_getaffinity(0)=={44}","os.sched_getaffinity(0)=={41}"),
        ("importlib.metadata.version('transformers')=='5.5.0'","importlib.metadata.version('transformers')=='5.8.0'"),
        ('TRL028-import-utils-original-v1.py','TRL028-import-utils-original-large-v1.py'),
        ('TRL028-import-compat-v1.json','TRL028-import-compat-large-v1.json'),
        ('.baseline32k-compat-v1.tmp','.baseline32k-large-compat-v1.tmp'),
        ('distribution_metadata_101_unchanged=True','distribution_metadata_103_unchanged=True'),
        ('Isolated101 locked distributions plus declared TRL028/HF550 boolean-availability compatibility source patch; original install receipt remains immutable.',
         'Fresh103 locked distributions plus declared TRL028/HF580 boolean-availability compatibility source patch; interrupted101 reference and all installation receipts remain immutable.')]
    for before,after in pairs:assert changed.count(before)==1;changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(pairs):inverse=inverse.replace(after,before)
    assert inverse==original
    return manifest,original,changed,pairs

def apply():
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==BOOT and not RECEIPT.exists()
    manifest,original,changed,pairs=represented_sources()
    runtime=json.loads((HERE/'baseline32k-unsloth-large-persistent-runtime-v1.json').read_text())
    installed=json.loads((HERE/'baseline32k-unsloth-large-package-install-v2.json').read_text())
    assert runtime['passed'] and installed['passed'] and runtime['container_id']==installed['container_id']==manifest['keeper_id']
    assert installed['source_SHA256']==PINNED['baseline32k-unsloth-large-package-install-v2.py']
    assert installed['lock_SHA256']==PINNED['baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt']
    inspected=json.loads(subprocess.check_output(['docker','inspect',KEEPER],text=True,timeout=10))[0]
    config=inspected['HostConfig']
    assert inspected['Id']==runtime['container_id'] and inspected['State']['Running']
    assert inspected['Config']['Labels']['gemma-swe.unsloth-owner']=='baseline32k-unsloth-large-persistent-runtime-v1'
    assert config['Runtime']=='runc' and config['ReadonlyRootfs'] and config['CpusetCpus']=='41'
    assert config['Memory']==config['MemorySwap']==16*2**30 and not config.get('DeviceRequests') and not config.get('Devices')
    assert len({m['Destination'] for m in inspected['Mounts']})==len(inspected['Mounts'])
    assert {m['Destination']:m for m in inspected['Mounts']}=={m['Destination']:m for m in runtime['mounts']}
    queue=json.loads((HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/status.json').read_text())
    prior.idle_cpu_install(queue)
    tree=ast.parse(changed);tree.body.pop()
    code='import resource;resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));scope={"__file__":'+repr(str(SOURCE))+',"__name__":"_fresh103_compat"};exec(compile('+repr(ast.unparse(tree))+','+repr(str(SOURCE))+',"exec"),scope);scope["apply"]()'
    argv=['docker','exec','-e','BASELINE32K_TRL028_COMPAT_ROOT_ALLOWED=1','-e','CUDA_VISIBLE_DEVICES=',
        '-e','TRL028_ORIGINAL_SOURCE_SHA256='+ORIGINAL_SHA,'-e','TRL028_PATCHED_SOURCE_SHA256='+PATCHED_SHA,
        KEEPER,'/env/venv/bin/python','-B','-c',code]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=15)
    assert len(result.stdout)+len(result.stderr)<=65536
    report=dict(passed=result.returncode==0,keeper_id=runtime['container_id'],boot_id=BOOT,source_SHA256=sha(__file__),install_receipt_SHA256=PINNED['baseline32k-unsloth-large-package-install-v2.json'],export_manifest_SHA256=EXPORT_SHA,lock_SHA256=installed['lock_SHA256'],exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,inside_source_inverse=True,source_only_changes=pairs,CPU=41,framework_GPU_calls=0,model_dataset_loads=0,network_downloads=0,runtime_import_qualification=None)
    if result.returncode==0:
        report['inside_receipt']=json.loads(result.stdout)
        assert report['inside_receipt']['original_sha256']==ORIGINAL_SHA and report['inside_receipt']['patched_sha256']==PATCHED_SHA
    prior.base.write(RECEIPT,report)
    print(json.dumps(report));return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--apply',action='store_true')
    if parser.parse_args().apply:raise SystemExit(apply())
    print('{"default_off":true,"Docker_calls":0,"framework_GPU_calls":0,"patch_applied":false}')
