"""Private queue lock composition for the frozen bounded original startup parent."""
import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PARENT = HERE / 'grpo31-vllm-megakernel-resume-20261011-scheduler-parent-v1.py'
PARENT_SHA = 'b75d7f3310ab95f073aeae6048e350eff509635eea6556b9b4c32c9ff6351950'
LAB = ROOT / 'grpo_workstation_lab/orchestration'
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_ref(ref):
    path = Path(ref['path'])
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
        and 0 < path.stat().st_size == ref['bytes'] <= 2**21, 'Bounded canonical exact metadata')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Exact metadata digest')
    return json.loads(raw)


class BorrowedLock:
    def __init__(self, descriptor):
        self.descriptor = descriptor

    def open(self, mode):
        require(mode == 'a+', 'Original lab lock open mode')
        return os.fdopen(os.dup(self.descriptor), mode)


def private_run_tree(raw):
    original = ast.parse(raw)
    tree = ast.parse(raw)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    marker = "exec(compile(lease_tree(), str(LEASE), 'exec'), lease.__dict__)"
    slots = [i for i, n in enumerate(run.body) if ast.unparse(n) == marker]
    require(len(slots) == 1, 'One source-derived private lease construction')
    index = slots[0] + 1
    run.body.insert(index, ast.parse('lease.LOCK = _root_borrowed_lock').body[0])
    inverse = ast.parse(ast.unparse(tree))
    inverse_run = next(n for n in inverse.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    del inverse_run.body[index]
    require(ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False),
        'Whole unchanged parent inverse except exact inherited lock object')
    return ast.fix_missing_locations(tree)


def inherited(path, lock_kind):
    matches = []
    for p in Path('/proc/self/fd').iterdir():
        try:
            if os.readlink(p) == str(path):
                matches.append(int(p.name))
        except FileNotFoundError:
            continue
    require(len(matches) == 1, 'Exactly one inherited queue descriptor: ' + str(path))
    fd = matches[0]
    actual, expected = os.fstat(fd), path.stat()
    require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), 'Same live lock inode')
    info = Path('/proc/self/fdinfo/' + str(fd)).read_text()
    require(len(info) <= 4096 and ('FLOCK  ADVISORY  ' + lock_kind) in info,
        'Actual inherited queue open-file-description lock')
    return fd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--permit', type=Path)
    parser.add_argument('--permit-sha')
    args = parser.parse_args()
    if not args.execute:
        require(args.permit is None and args.permit_sha is None, 'Default off')
        print(json.dumps(dict(status='DEFAULT_OFF_QUEUE_STARTUP_LOCK_HANDOFF', GPU_service_queue_actions=0)))
        return
    require(Path(sys.executable).resolve() == Path('/usr/bin/python3').resolve()
        and callable(getattr(os, 'pidfd_open', None)) and callable(getattr(signal, 'pidfd_send_signal', None)),
        'System Python coordinator with original callable PIDFD cleanup APIs')
    require(args.permit and args.permit_sha, 'Explicit root authority')
    permit_ref = dict(path=str(args.permit), bytes=args.permit.stat().st_size, sha256=args.permit_sha)
    plan = read_ref(permit_ref)
    review = read_ref(plan['queue_lock_composition_review'])
    require(plan['root_authorized_once'] is True and plan['queue_lab_EX_handoff_admitted'] is True
        and review['source_review_passed'] is True
        and review['reviewed_source_sha256'][str(Path(__file__).relative_to(ROOT))]
            == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'Root-reviewed exact private handoff')
    require(os.sched_getaffinity(0) == set(plan['child_CPU_affinity'] + [plan['parent_CPU_affinity']]),
        'Exact three reserved queue CPUs')
    lab_fd = inherited(LAB / 'lease.lock', 'READ')
    gpu_fd = inherited(LAB / 'gpu-leases' / (UUID + '.lock'), 'WRITE')
    require(plan.get("isolated_queue_GPU_indices") == list(range(6)), "All six cards held for inherited global EX isolation")
    for gpu_uuid in ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7', 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']:
        inherited(LAB / "gpu-leases" / (gpu_uuid + ".lock"), "WRITE")
    # The nonblocking conversion either owns the global EX lock or fails before
    # any actor action. Keep the original queue/daemon description alive.
    fcntl.flock(lab_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require('FLOCK  ADVISORY  WRITE' in Path('/proc/self/fdinfo/' + str(lab_fd)).read_text(), 'Actual lab EX handoff')
    require('FLOCK  ADVISORY  WRITE' in Path('/proc/self/fdinfo/' + str(gpu_fd)).read_text(), 'GPU0 EX retained')
    os.sched_setaffinity(0, {plan['parent_CPU_affinity']})
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    raw = PARENT.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PARENT_SHA, 'Frozen reviewed parent')
    module = ModuleType('_private_queue_startup_parent')
    module.__file__ = str(PARENT)
    module._root_borrowed_lock = BorrowedLock(lab_fd)
    exec(compile(raw, str(PARENT), 'exec'), module.__dict__)
    repaired = private_run_tree(module._compiled.encode())
    run_function = next(n for n in repaired.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[run_function], type_ignores=[])),
        str(PARENT) + ':private_queue_lock_object', 'exec'), module.__dict__)
    print(json.dumps(module.run(permit_ref), indent=2))
    # Queue's existing descriptor lifetime releases lab EX and GPU EX after the
    # parent closes its original terminal ownership and reconciles the lease.


if __name__ == '__main__':
    main()
