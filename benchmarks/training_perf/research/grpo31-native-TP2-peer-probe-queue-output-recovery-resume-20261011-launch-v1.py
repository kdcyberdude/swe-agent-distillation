"""Issue fresh pair evidence inside the queue's inherited exclusive leases."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
Q = 'grpo31-native-TP2-peer-probe-prep-resume-20261011-'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(path):
    raw = path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(ref):
    path = Path(ref['path']);require(path == path.resolve() and path.stat().st_size <= 2**20, 'Canonical metadata cap')
    require(reference(path) == ref, 'Exact root metadata source')
    return json.loads(path.read_bytes())


def create(path, value):
    with path.open('x') as handle:
        json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    path.chmod(0o444)
    return reference(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--config',type=Path);parser.add_argument('--config-sha256');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"actions":0}');return
    require(args.config and args.config.is_absolute() and reference(args.config)['sha256'] == args.config_sha256,
            'Exact independently admitted root launcher configuration')
    config=json.loads(args.config.read_bytes());prep=read(config['preparation']);limits=prep['limits'];pair=prep['pair_UUIDs']
    require(limits == dict(wall_seconds=45,CPUs=4,RAM_GiB=4,GPU_memory_MiB_each=1024,artifacts_MiB=2)
            and len(os.sched_getaffinity(0)) == 4 and os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(pair), 'Exact queue resources')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();require(boot == config['boot_id'], 'Current root boot')
    out=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prep['job_label']/'worker'
    require(args.output == out, 'Canonical queue output')
    out.mkdir(exist_ok=False)
    require(out.is_dir(), 'Canonical queue output')
    expected=[ROOT/'grpo_workstation_lab/orchestration/lease.lock']+[
        ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/(gpu+'.lock') for gpu in pair]
    inherited={}
    for name in os.listdir('/proc/self/fd'):
        try: target=Path(os.readlink('/proc/self/fd/'+name))
        except FileNotFoundError: continue
        if target in expected: inherited[target]=int(name)
    require(set(inherited) == set(expected), 'All exact inherited lab and pair lease descriptors')
    for path,fd in inherited.items():
        fcntl.flock(fd,(fcntl.LOCK_SH if path == expected[0] else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        os.set_inheritable(fd,True)
    # The queue supplies the owner gate before launch; the exact known graphics
    # processes must still have the admitted start identities while leases hold.
    for row in config['graphics_owners']:
        stat=Path('/proc/'+str(row['pid'])+'/stat').read_text().rsplit(')',1)[1].split()
        require(int(stat[19]) == row['start_ticks'], 'Admitted external graphics identity')
    libs=read(config['libraries']);review=read(config['source_review']);interpreter=read(libs['interpreter_identity'])
    require(libs['passed'] and review['source_review_passed'] and not review['blockers'], 'Source/library closure')
    ip=Path(interpreter['path']);s=ip.stat()
    require([s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns] == interpreter['stat'], 'Earned interpreter stat unchanged')
    issued=time.time();expires=issued+60;parent=os.getpid();ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
    common=dict(passed=True,job_label=prep['job_label'],boot_id=boot,pair_UUIDs=pair,limits=limits,run_id=uuid.uuid4().hex,expires_unix=expires)
    lease=create(out/'root-active-leases.json',dict(common,exclusive=True,active=True,inherited_FD_paths=[str(p) for p in expected]))
    owner=create(out/'root-live-owner.json',dict(common,torchrun_parent_pid=parent,torchrun_parent_start_ticks=ticks,
        admitted_graphics_owners=config['graphics_owners'],inherited_pair_leases_verified=True))
    cost=create(out/'root-runtime-cost.json',dict(common,decision='Resolve installed native TP2 backend and direct IPC eager/graph visibility',
        model_or_CPU_tensor_transport=False,why_cheaper_evidence_insufficient='Source-only access and atomics flags cannot prove native runtime visibility'))
    permit=dict(schema='grpo31_native_TP2_peer_probe_root_permit_v1',root_authorized=True,pair_UUIDs=pair,
        physical_GPUs=[0,1],excluded_GPU=6,limits=limits,preparation=config['preparation'],worker=config['worker'],
        boot_id=boot,issued_unix=issued,expires_unix=expires,torchrun_parent_pid=parent,torchrun_parent_start_ticks=ticks,
        job_label=prep['job_label'],run_id=common['run_id'],diagnostic_only=True,no_model=True,no_CPU_tensor_transport=True,
        lease=lease,owner=owner,cost=cost,source_review=config['source_review'],libraries=config['libraries'],result_directory=str(out))
    permit_ref=create(out/'root-permit.json',permit)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ.update(prep['native_environment']);os.environ.update(GRPO31_TP2_PEER_PROBE='1',
        VLLM_NCCL_SO_PATH=libs['libraries']['nccl']['path'],VLLM_NO_USAGE_STATS='1',VLLM_DO_NOT_TRACK='1')
    command=[arg.replace('ROOT_FRESH_PERMIT',permit_ref['path']).replace('ROOT_PERMIT_BYTES',str(permit_ref['bytes']))
             .replace('ROOT_PERMIT_SHA',permit_ref['sha256']) for arg in prep['future_command']]
    require(command[0] == str(ROOT/'benchmarks/.venv/bin/python'), 'Exact native interpreter alias')
    os.execv(command[0],command)


if __name__ == '__main__':main()
