"""Bounded RAM prelaunch regression using retained B metadata and the real call chain."""
import ast
import builtins
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
P = 'grpo31-private-startup-command-recovery-resume-20261011-'
E = 'grpo31-private-startup-entry-recovery-resume-20261011-'
R = 'grpo31-root-bounded-startup-resume-20261011-'
MANIFEST = ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1MEGASTART11B/manifest.json'
OUT = H / (P + 'proof-v1.json')
READ_BYTES = 0
PINS = {}
NEGATIVES = 0


def read(path):
    global READ_BYTES
    path = Path(path); size = path.stat().st_size; assert 0 < size <= 2**21
    value = path.read_bytes(); assert len(value) == size
    READ_BYTES += size; assert READ_BYTES <= 32 * 2**20
    PINS[str(path)] = dict(path=str(path), bytes=size, sha256=hashlib.sha256(value).hexdigest())
    return value


def encoded(value): return (json.dumps(value, indent=2) + '\n').encode()


def reference(path, value):
    return dict(path=str(path), bytes=len(value), sha256=hashlib.sha256(value).hexdigest())


def load(path):
    m = ModuleType('_command_recovery_proof'); m.__file__ = str(path)
    exec(compile(read(path), str(path), 'exec'), vars(m)); return m


class BeforeLabLock(BaseException): pass


def chain(new, changed=None):
    manifest = json.loads(read(MANIFEST))
    assert PINS[str(MANIFEST)]['sha256'] == 'f4f8ddef6d312b77dcaf1bf5650a36bbf5baf9d9e0e1c94621f05557d2ce984a'
    root_permit_path = H / (R + 'parent-permit-v2.json')
    root_permit = json.loads(read(root_permit_path))
    assert PINS[str(root_permit_path)]['sha256'] == 'b31c72cfa184655a4b181f814a69deaafc7929a283540d64d2fbbf9e00d9d708'
    memory = {str(MANIFEST): encoded(manifest), str(root_permit_path): encoded(root_permit)}
    # Exact bytes, not a reconstructed historical pin, back all retained refs.
    memory[str(MANIFEST)] = read(MANIFEST); memory[str(root_permit_path)] = read(root_permit_path)
    for name in ('parent_preparation', 'independent_parent_review', 'startup_admission',
                 'root_current_boot_authority_review', 'native_library_hash', 'lease_and_availability_authority',
                 'queue_lock_composition_review'):
        spec = root_permit[name]; value = read(Path(spec['path']))
        assert reference(spec['path'], value) == spec; memory[spec['path']] = value
    startup = json.loads(memory[root_permit['startup_admission']['path']])
    for name in ('original_diagnostic_packet', 'private_preparation'):
        spec = startup[name]; value = read(Path(spec['path']))
        assert reference(spec['path'], value) == spec; memory[spec['path']] = value
    native = json.loads(memory[root_permit['native_library_hash']['path']])
    parent_path = H / ((P if new else E) + 'parent-v1.py')
    parent_bytes = read(parent_path)
    wrapper_path = H / (R + 'queue-wrapper-v2.py')
    wrapper_bytes = read(wrapper_path)
    old_parent = E + 'parent-v1.py'
    if new:
        prep_path = H / (P + 'parent-preparation-v1.json')
        prep_bytes = read(prep_path); prep = json.loads(prep_bytes)
        memory[str(prep_path)] = prep_bytes
        manifest['source_sha256'].update(prep['source_sha256'])
        manifest['source_sha256'][str(prep_path.relative_to(ROOT))] = hashlib.sha256(prep_bytes).hexdigest()
        inverse = copy.deepcopy(manifest); inverse['source_sha256'] = json.loads(memory[str(MANIFEST)])['source_sha256']
        assert inverse == json.loads(memory[str(MANIFEST)]), 'Only RAM source union differs from retained B'
        memory[str(MANIFEST)] = encoded(manifest)
        root_permit['sealed_manifest'] = reference(MANIFEST, memory[str(MANIFEST)])
        root_permit['parent_preparation'] = reference(prep_path, prep_bytes)
        review_path = H / (P + 'RAM-source-review.json')
        review_bytes = encoded(dict(source_review_passed=True, reviewed_source_sha256=prep['source_sha256']))
        memory[str(review_path)] = review_bytes; root_permit['independent_parent_review'] = reference(review_path, review_bytes)
        code = wrapper_bytes.decode()
        before = "PARENT = HERE / '" + old_parent + "'"
        after = "PARENT = HERE / '" + P + "parent-v1.py'"
        assert code.count(before) == 1; code = code.replace(before, after)
        old_sha = 'a8453aea145afe2801f753ea9421eea682c046445416302dd35694258bfdd56a'
        new_sha = hashlib.sha256(parent_bytes).hexdigest()
        assert code.count(old_sha) == 1; code = code.replace(old_sha, new_sha)
        assert code.replace(new_sha, old_sha).replace(after, before).encode() == wrapper_bytes
        wrapper_bytes = code.encode(); wrapper_path = H / (P + 'RAM-queue-wrapper.py')
        queue_review_path = H / (P + 'RAM-queue-review.json')
        queue_review_bytes = encoded(dict(source_review_passed=True, reviewed_source_sha256={
            str(wrapper_path.relative_to(ROOT)): hashlib.sha256(wrapper_bytes).hexdigest()}))
        memory[str(queue_review_path)] = queue_review_bytes
        root_permit['queue_lock_composition_review'] = reference(queue_review_path, queue_review_bytes)
        memory[str(root_permit_path)] = encoded(root_permit)
    if changed:
        changed(manifest, root_permit)
        memory[str(MANIFEST)] = encoded(manifest)
        root_permit['sealed_manifest'] = reference(MANIFEST, memory[str(MANIFEST)])
        memory[str(root_permit_path)] = encoded(root_permit)
    memory[str(wrapper_path)] = wrapper_bytes
    memory['/proc/sys/kernel/random/boot_id'] = b'16a0d926-5510-458c-b152-0d03b3cbc079\n'
    memory['/proc/self/fdinfo/71'] = memory['/proc/self/fdinfo/72'] = b'FLOCK  ADVISORY  WRITE\n'
    calls, writes = [], []
    class RAMPath(PurePosixPath):
        def resolve(self): return self
        def is_symlink(self): return False
        def is_file(self): return str(self) in memory or str(self) in SOURCE_ALLOW
        def stat(self):
            if str(self) == native['path']:
                s = native['stat']; return SimpleNamespace(st_dev=s[0], st_ino=s[1], st_size=s[2], st_mtime_ns=s[3])
            value = self.read_bytes(); return SimpleNamespace(st_size=len(value))
        def read_bytes(self):
            if str(self) in memory: return memory[str(self)]
            assert str(self) in SOURCE_ALLOW, 'No payload or undeclared runtime read'; return read(Path(str(self)))
        def read_text(self): return self.read_bytes().decode()
        def mkdir(self, **kwargs): calls.append(('RAM_artifact_mkdir', str(self)))
    def native_lock_open(fd, mode):
        assert fd == 71 and mode == 'a+'
        assert calls[-1] == ('RAM_artifact_mkdir', manifest['resource_request']['artifact_root'])
        assert any(c[0] == 'approved_systemd_command' for c in calls)
        calls.append(('before_lab_lock',)); raise BeforeLabLock()
    wrapper_os = SimpleNamespace(environ={}, sched_getaffinity=lambda _: set(root_permit['child_CPU_affinity'] + [root_permit['parent_CPU_affinity']]),
        sched_setaffinity=lambda pid, cpus: calls.append(('RAM_parent_affinity', sorted(cpus))),
        dup=lambda fd: fd, fdopen=native_lock_open)
    real_exec = builtins.exec
    def collaborate(code, namespace=None, local=None):
        result = real_exec(code, namespace, local) if namespace is not None else real_exec(code)
        if namespace is not None and namespace.get('__file__') == str(ROOT / 'grpo_workstation_lab/orchestration/lease_run.py') and 'launch' in namespace:
            namespace['Path'] = RAMPath
        if (namespace is not None and namespace.get('__file__') == str(parent_path)
                and ('WORKER_SHA' in code.co_names if new else '_original_authority' in code.co_names)
                and 'run' in namespace and not namespace.get('_RAM_bound')):
            namespace['_RAM_bound'] = True
            namespace['Path'] = RAMPath
            namespace['os'] = SimpleNamespace(sched_getaffinity=lambda _: {root_permit['parent_CPU_affinity']})
            namespace['signal'] = SimpleNamespace(ITIMER_REAL=0, setitimer=lambda *args: calls.append(('RAM_timer', args)))
            original_authority = namespace['authority']
            def authority():
                a = original_authority()
                if new: a._command_prior.Path = RAMPath
                original_load = a.load
                def select(path, digest):
                    m = original_load(Path(str(path)), digest)
                    if str(path) == str(a.PRIOR): m.Path = RAMPath
                    if str(path) == str(a.ASSEMBLY):
                        m.Path = RAMPath
                        m.diagnostic = lambda packet: SimpleNamespace(preflight=lambda path, role, runtime=False: copy.deepcopy(manifest))
                    return m
                a.load = select
                approved = a.owned_startup_command
                def observed_command(m, cpus):
                    argv = approved(m, cpus)
                    assert argv[-len(m['command']):] == m['command']
                    assert argv.count('--property=RuntimeMaxSec=300') == 1
                    assert '--property=AllowedCPUs=' + ','.join(map(str, cpus)) in argv
                    for token in ('--property=TimeoutStopSec=90', '--property=KillMode=control-group',
                                  '--property=Restart=no', '--property=MemorySwapMax=0',
                                  '--setenv=OMP_NUM_THREADS=8', '--setenv=MKL_NUM_THREADS=8', '--setenv=OPENBLAS_NUM_THREADS=8'):
                        assert token in argv
                    calls.append(('approved_systemd_command', argv)); return argv
                a.owned_startup_command = observed_command
                return a
            namespace['authority'] = authority
            original_ownership = namespace['ownership']
            def ownership():
                own = original_ownership()
                own.create = lambda path, row: writes.append((str(path), copy.deepcopy(row)))
                return own
            namespace['ownership'] = ownership
        return result
    saved_exec, saved_argv = builtins.exec, sys.argv
    builtins.exec = collaborate
    permit_ref = reference(root_permit_path, memory[str(root_permit_path)])
    sys.argv = [str(wrapper_path), '--execute', '--permit', str(root_permit_path), '--permit-sha', permit_ref['sha256']]
    namespace = dict(__name__='__main__', __file__=str(wrapper_path))
    try:
        tree = ast.parse(wrapper_bytes)
        definitions = ast.Module(body=tree.body[:-1], type_ignores=[])
        real_exec(compile(definitions, str(wrapper_path), 'exec'), namespace)
        namespace['Path'] = RAMPath
        namespace['os'] = wrapper_os
        namespace['resource'] = SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS, setrlimit=lambda *args: calls.append(('RAM_rlimit', args)))
        namespace['fcntl'] = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *args: calls.append(('RAM_queue_lock_conversion', args)))
        def inherited(path, kind):
            assert (str(path), kind) in ((str(ROOT / 'grpo_workstation_lab/orchestration/lease.lock'), 'READ'),
                (str(ROOT / 'grpo_workstation_lab/orchestration/gpu-leases/GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4.lock'), 'WRITE'))
            return 71 if kind == 'READ' else 72
        namespace['inherited'] = inherited
        real_exec(compile(ast.Module(body=[tree.body[-1]], type_ignores=[]), str(wrapper_path), 'exec'), namespace)
    except BeforeLabLock:
        assert new and len(writes) == 2 and [Path(p).name for p, _ in writes] == ['startup-parent-attempt-v1.json', 'startup-parent-failure-v1.json']
        assert writes[-1][1]['owner'] is None and writes[-1][1]['unknown_owner_never_signaled'] is True
        assert writes[-1][1]['terminal_cleanup_verified'] is False and writes[-1][1]['lease_release_permitted'] is False
        assert len([c for c in calls if c[0] == 'approved_systemd_command']) == 1
        return calls
    finally:
        builtins.exec, sys.argv = saved_exec, saved_argv
    raise AssertionError('No pre-lock sentinel')


def main():
    global SOURCE_ALLOW, NEGATIVES
    assert os.sched_getaffinity(0) == {43} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (2**30,)*2); signal.alarm(120); began = time.monotonic()
    audited_bytes = [0]
    SOURCE_ALLOW = {str(p) for p in [H / (P + 'parent-v1.py'), H / (P + 'parent-preparation-v1.json'),
        H / (E + 'parent-v1.py'), H / (E + 'assembly-v1.py'), H / (E + 'worker-v1.py'), H / (E + 'preparation-v1.json'),
        H / 'grpo31-private-startup-parent-resume-20261011-parent-v1.py',
        H / 'grpo31-current-boot-startup-authority-resume-20261011-helper-v1.py',
        H / 'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py',
        ROOT / 'grpo_workstation_lab/orchestration/lease_run.py',
        ROOT / 'grpo_workstation_lab/orchestration/qatservicev90_eval_parent_support_v1.py']}
    def audit(event, args):
        if event == 'import': assert args[0].split('.')[0] not in ('torch', 'vllm', 'triton', 'transformers')
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(ROOT):
                assert path.suffix in ('.py', '.json', '.txt') and not path.is_relative_to(ROOT / 'models'), 'No payload'
                flags = args[2]; mode = args[1]
                writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC) or mode is not None and any(c in mode for c in 'wa+')
                if writing: assert path == OUT
                else:
                    size = path.stat().st_size; assert size <= 2**21
                    audited_bytes[0] += size; assert audited_bytes[0] <= 32 * 2**20
    sys.addaudithook(audit)
    closure = json.loads(read(H / (R + 'prelaunch-failure-closure-v2.json')))
    log = read(Path(closure['actual_failure']['path']))
    assert reference(closure['actual_failure']['path'], log) == closure['actual_failure']
    assert b'Exact original actor manifest and separately root-allocated eight CPUs' in log
    assert closure['no_matching_lab_lease_or_active_job'] and closure['no_child_launch_record']
    parent = load(H / (P + 'parent-v1.py')); a = parent.authority()
    assert a._repaired_command_source.replace("'" + E + "worker-v1.py'", "'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'") == a._original_command_source
    assert parent._compiled.replace("PREFIX = '" + P + "'", "PREFIX = '" + E + "'") == parent._prior_compiled
    represented = json.loads(read(MANIFEST))
    missing = copy.deepcopy(represented)
    del missing['source_sha256'][str(parent.WORKER.relative_to(ROOT))]
    try: a.owned_startup_command(missing, list(range(8)))
    except ValueError as exc:
        assert str(exc) == 'Exact reviewed worker file and sealed source pin'; NEGATIVES += 1
    else: raise AssertionError('Missing worker sealed pin accepted')
    saved_sha = parent.WORKER_SHA; parent.WORKER_SHA = '0' * 64
    try:
        try: a.owned_startup_command(represented, list(range(8)))
        except ValueError as exc:
            assert str(exc) == 'Exact retained metadata/source SHA'; NEGATIVES += 1
        else: raise AssertionError('Wrong reviewed current worker SHA accepted')
    finally: parent.WORKER_SHA = saved_sha
    try: chain(False)
    except ValueError as exc:
        assert str(exc) == 'Exact original actor manifest and separately root-allocated eight CPUs'; NEGATIVES += 1
    else: raise AssertionError('Retained old command unexpectedly accepted')
    calls = chain(True)
    changes = [
        lambda m, p: m['command'].__setitem__(3, str(H / 'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py')),
        lambda m, p: m['source_sha256'].__setitem__(str((H / (E + 'worker-v1.py')).relative_to(ROOT)), '0' * 64),
        lambda m, p: p.__setitem__('child_CPU_affinity', [0] * 8),
        lambda m, p: m['resource_request'].__setitem__('timeout_seconds', 300),
        lambda m, p: m['resource_request'].__setitem__('host_ram_peak_gib_estimate', 65),
        lambda m, p: m['resource_request'].__setitem__('physical_gpu_indices', [1]),
        lambda m, p: p.__setitem__('exclusive_GPU0_queue_reservation_held_until_terminal', False),
    ]
    for change in changes:
        try: chain(True, change)
        except ValueError: NEGATIVES += 1
        else: raise AssertionError('Changed authority/command accepted')
    saved = sys.argv; sys.argv = [str(H / (P + 'parent-v1.py'))]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as output: parent.main()
        assert json.loads(output.getvalue())['GPU_service_queue_actions'] == 0
    finally: sys.argv = saved
    result = dict(schema='grpo31_private_startup_command_recovery_CPU_prelaunch_proof_v1', passed=True,
        gates=['Retained actual B failure/log pin and no-reservation scope preserved',
            'Whole command inverse changes one expected worker literal; exact file SHA and sealed-source guard added',
            'Parent body inverse changes preparation prefix only; entry assembly/native/resource/ownership sources retained',
            'Actual private queue wrapper main→parent.run→lease.launch→owned command reaches BorrowedLock.open sentinel',
            'Real approved systemd command retains CPU/env/RuntimeMaxSec300/stop90/no-swap/kill/no-restart checks',
            'Retained B exact metadata control reproduces old failure; seven call-chain negatives and two direct current-file/sealed-pin negatives reject', 'Physical default-off parent inert'],
        negative_controls=NEGATIVES, retained_manifest=PINS[str(MANIFEST)], retained_root_permit=PINS[str(H / (R + 'parent-permit-v2.json'))],
        retained_prelaunch_failure=PINS[str(H / (R + 'prelaunch-failure-closure-v2.json'))], source_and_metadata_pins=PINS,
        approved_command=next(c[1] for c in calls if c[0] == 'approved_systemd_command'),
        fixture_scope='Actual retained B dictionaries. Candidate RAM clone adds only new source/preparation/review pins. Real command body and call chain; model/header preflight and lock/process/resource observations are explicit RAM collaborators.',
        before_LAB_lock_reservation_state_systemd=True, root_authority_issued=False, dispatch_ready=False,
        resource=dict(CPU_affinity=[43], math_threads=1, CUDA_VISIBLE_DEVICES='', wall_seconds=time.monotonic()-began,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, source_metadata_read_bytes=audited_bytes[0], source_metadata_helper_read_bytes=READ_BYTES,
            framework_GPU_service_queue_lease_actions=0, payload_header_DSO_archive_bytes=0),
        qualification=dict(actual_startup=False, fit=False, M1=False, whole_GRPO_cycle=False, numerical=False, performance=False))
    OUT.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(dict(passed=True, gates=len(result['gates']), negatives=NEGATIVES, resource=result['resource'])))


if __name__ == '__main__': main()
