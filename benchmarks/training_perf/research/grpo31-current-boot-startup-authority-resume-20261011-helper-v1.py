"""Default-off retained-authority bridge and owned300s command derivation; no launch."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-current-boot-startup-authority-resume-20261011-'
MODEL = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
CHECKPOINT = MODEL / 'model.safetensors'
FULL_HASH = HERE / 'large-SFT-postrestart-checkpoint-fullhash-20261010-result-v1.json'
FULL_HASH_SHA = 'df6695568dc945c594adeab872235e492bcbc96af9f6ca3aa2a8026680c66cb0'
CONFIG_SHA = 'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
LEASE = ROOT / 'grpo_workstation_lab/orchestration/lease_run.py'
LEASE_SHA = '0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307'


def require(ok, message):
    if not ok: raise ValueError(message)


def metadata(path, expected=None):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.is_file() and 0 < path.stat().st_size <= 2 * 1024**2, 'Canonical bounded metadata/source')
    require(path.suffix in ('.json', '.py', '.md'), 'No model/native library payload reads')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or digest == expected, 'Exact retained metadata/source SHA')
    return raw, dict(path=str(path), bytes=len(raw), sha256=digest)


def stat_identity(path):
    path = Path(path)
    require(path.resolve() == path and not path.is_symlink(), 'Exact canonical file identity')
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def reusable(receipt, current_stat, boot_id, config_sha, weight_names):
    require(receipt['schema'] == 'root_postrestart_checkpoint_full_identity_v1'
            and receipt['passed'] is True and receipt['boot_id'] == boot_id
            and receipt['model_path'] == str(CHECKPOINT)
            and receipt['full_SHA256'] == BASE_SHA
            and receipt['current_stat'] == current_stat
            and receipt['logical_payload_bytes_read'] == current_stat[2]
            and receipt['full_checkpoint_passes'] == 1
            and receipt['fd_and_path_stats_unchanged'] is True
            and receipt['full_payload_byte_identity_verified'] is True,
            'Complete matching current-boot root full-hash authority')
    require(config_sha == CONFIG_SHA and weight_names == ['model.safetensors']
            and receipt['header_SHA256'] == '0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd'
            and receipt['header_bytes'] == 266880, 'Exact current actor config/all checkpoint files/header identity')


def checkpoint_bridge():
    raw, retained = metadata(FULL_HASH, FULL_HASH_SHA)
    receipt = json.loads(raw)
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    before = stat_identity(CHECKPOINT)
    _, config_ref = metadata(MODEL / 'config.json', CONFIG_SHA)
    names = sorted(p.name for p in MODEL.iterdir() if p.suffix in ('.safetensors', '.bin', '.pt', '.pth'))
    require(before == stat_identity(CHECKPOINT), 'Checkpoint stat stable during metadata observation')
    reusable(receipt, before, boot, config_ref['sha256'], names)
    return dict(kind='grpo31_current_boot_checkpoint_retained_authority_bridge_v1', status='pass',
        metadata_observed_utc=datetime.now(timezone.utc).isoformat(),
        model_path=str(CHECKPOINT),sha256=BASE_SHA,bytes=before[2],boot_id=boot,
        current_file_identity=dict(zip(('device','inode','size','mtime_ns'),before)),
        original_full_hash_matches=True,model_modified=False,
        retained_root_full_hash_receipt=retained,retained_full_hash_observed_utc=receipt['utc'],
        retained_root_full_hash_observed_boot_id=receipt['boot_id'],
        header_SHA256_observed_in_root_full_hash=receipt['header_SHA256'],retained_header_bytes=receipt['header_bytes'],
        config=config_ref,all_weight_filenames=names,
        current_stat_observed_now=True,new_full_payload_rehashed=False,model_payload_bytes_read_this_invocation=0,
        header_bytes_read_this_invocation=0,root_authorized_actor_startup=False,
        scope='Legacy-compatible identity fields derived from exact current-boot root full-pass plus same current stat; no new hash/header observation, actor admission, fit or quality.')


def owned_timeout_tree():
    raw, _ = metadata(LEASE, LEASE_SHA)
    original = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'systemd_command')
    tree = copy.deepcopy(original)
    after = 'req = dict(manifest["resource_request"], timeout_seconds=300)'
    index = next(i for i,n in enumerate(tree.body) if ast.unparse(n) == "req = manifest['resource_request']")
    tree.body[index] = ast.parse(after).body[0]
    inverse = copy.deepcopy(tree);inverse.body[index] = copy.deepcopy(original.body[index])
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),'Whole original owned systemd command inverse')
    return ast.fix_missing_locations(ast.Module(body=[tree],type_ignores=[]))


def owned_startup_command(manifest, cpus):
    req=manifest['resource_request']
    require(re.fullmatch('RESUMHEADPP1[A-Z0-9]{1,48}',manifest['id'])
            and manifest['unit']=='grpo-lab-'+manifest['id'].lower()+'.service'
            and req['timeout_seconds']==4500 and req['timeout_stop_seconds']==90
            and req['cpu_threads']==8 and req['host_ram_peak_gib_estimate']==64
            and req['host_ram_reserve_gib']==0 and req['physical_gpu_indices']==[0]
            and req['artifact_root']==str(ROOT/'grpo_workstation_lab/experiments'/manifest['id'])
            and manifest['command']==['/usr/bin/env','--chdir='+str(ROOT),str(ROOT/'benchmarks/.venv/bin/python'),
                str(HERE/'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'),
                '--worker','--manifest',str(ROOT/'grpo_workstation_lab/experiments'/manifest['id']/'manifest.json')]
            and len(cpus)==8 and len(set(cpus))==8 and all(type(c) is int and 0<=c<(os.cpu_count() or 1) for c in cpus),
            'Exact original actor manifest and separately root-allocated eight CPUs')
    namespace=dict(Path=Path)
    exec(compile(owned_timeout_tree(),str(LEASE)+':private_owned_startup300s','exec'),namespace)
    command=namespace['systemd_command'](manifest)
    position=command.index(manifest['command'][0])
    command[position:position]=['--property=AllowedCPUs='+','.join(map(str,cpus)),
        '--setenv=OMP_NUM_THREADS=8','--setenv=MKL_NUM_THREADS=8','--setenv=OPENBLAS_NUM_THREADS=8',
        '--setenv=PYTHONDONTWRITEBYTECODE=1']
    require(command.count('--property=RuntimeMaxSec=300')==1
            and '--property=RuntimeMaxSec=4500' not in command
            and '--property=TimeoutStopSec=90' in command
            and '--property=KillMode=control-group' in command
            and '--property=Restart=no' in command and '--property=MemorySwapMax=0' in command,
            'Literal independent300s owned lifetime; unchanged owned cleanup and resources')
    return command


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen',action='store_true')
    args=parser.parse_args()
    if not args.screen:
        print(json.dumps(dict(status='DEFAULT_OFF_CURRENT_BOOT_AUTHORITY',actor_launches=0,model_payload_bytes=0)))
        return
    print(json.dumps(checkpoint_bridge(),indent=2))


if __name__=='__main__':main()
