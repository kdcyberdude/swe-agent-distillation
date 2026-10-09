"""Default-off storage allocation screen; every original action still fsyncs."""
import argparse
import ctypes
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import time

import grpo31_TRAIN7_action_journal_CPU_audit_resume_20261009_v5 as authority

HERE = Path(__file__).resolve().parent
HELD = HERE / 'grpo31-v5-keep-size-storage-replay-resume-20261009-preparation-v1.json'


def stat_identity(path):
    s = Path(path).stat()
    return {'device': s.st_dev, 'inode': s.st_ino, 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def replay(plan, root):
    read, require, writer = authority.read_small, authority.require, authority.writer
    held = read(HELD)
    require(plan['root_authorized_once'] is True and plan['storage_contention_guard_met'] is True
        and bool(plan['storage_contention_evidence']) and plan['held_preparation'] == {'path': str(HELD), 'sha256': authority.sha(HELD)}, 'Fresh root admission and storage scheduling evidence required')
    require(plan['source_sha256'] == held['source_sha256'], 'Exact prespecified source pins')
    for path, expected in held['source_sha256'].items():
        require(Path(path).stat().st_size <= 2**20 and authority.sha(path) == expected, 'Fresh compact pin: ' + path)
    audit = read(held['contract_audit']['path'])
    require(authority.sha(held['contract_audit']['path']) == held['contract_audit']['sha256']
        and audit['status'] == 'ONE_RETAINED_REQUEST_SOURCE_FSYNC_TRIPLET_TERMINAL_RECOVERY_JOINED'
        and audit['required_durability_batching_or_relaxation_admitted'] is False, 'Successful retained contract audit; no durability relaxation')
    journal = Path(held['retained_journal']['path'])
    require(stat_identity(journal) == held['retained_journal']['stat_identity'], 'Retained audited journal unchanged stat witness')
    b = read(journal.parent / 'install.json')['binding']
    packets, tip = [], writer.codec.ZERO
    for kind, action in authority.stream.iter_journal(journal, b, 16 * 2**20, 2048):
        require(kind == 'action' and action['sequence'] == len(packets), 'Exact original retained prefix')
        packet, next_tip = writer.codec.frame(action['sequence'], tip, b, action['records'])
        require(next_tip == action['frame_sha256'], 'Reconstructed packet exactly matches original frame digest')
        packets.append(packet)
        tip = next_tip
        if len(packets) == 64:
            break
    payload = b''.join(packets)
    require(len(packets) == 64 and len(payload) <= 512 * 2**10, 'Prespecified first64 actions, <=512 KiB prefix')
    require(not root.exists() and root.parent.stat().st_dev == journal.stat().st_dev, 'New private replay directory on exact original filesystem')
    fs = os.statvfs(root.parent)
    require(fs.f_bavail * fs.f_frsize >= 64 * 2**20, 'At least 64 MiB available before <=16 MiB retained scratch')
    root.mkdir(mode=0o700)
    libc = ctypes.CDLL(None, use_errno=True)
    allocate = libc.fallocate
    allocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong)
    allocate.restype = ctypes.c_int
    samples, paired = [], []
    orders = [('append', 'keep_size'), ('keep_size', 'append'), ('append', 'keep_size'), ('keep_size', 'append')]
    for pair, order in enumerate(orders):
        current = {}
        for variant in order:
            path = root / f'pair{pair}-{variant}.journal'
            start = time.perf_counter_ns()
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                if variant == 'keep_size':
                    if allocate(fd, 1, 0, len(payload)) != 0:  # FALLOC_FL_KEEP_SIZE
                        code = ctypes.get_errno()
                        raise OSError(code, os.strerror(code))
                    require(os.fstat(fd).st_size == 0, 'KEEP_SIZE must preserve zero logical length')
                os.fsync(fd)
                directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
                setup_ns = time.perf_counter_ns() - start
                action_ns, acked, size = [], 0, 0
                for packet in packets:
                    began = time.perf_counter_ns()
                    writer.write_all(fd, packet)
                    os.fsync(fd)  # Required on every action, in both variants.
                    elapsed = time.perf_counter_ns() - began
                    acked += 1  # No acknowledgment until successful fsync return.
                    size += len(packet)
                    require(os.fstat(fd).st_size == size, 'Exact original prefix length after every acknowledged action')
                    action_ns.append(elapsed)
                require(acked == 64, 'Exactly64 per-action fsync acknowledgments')
            finally:
                os.close(fd)
            whole_ns = time.perf_counter_ns() - start
            require(path.read_bytes() == payload, 'Exact complete represented file bytes; no visible preallocation padding')
            recovered = list(authority.stream.iter_journal(path, b, len(payload), 64))
            require(len(recovered) == 64 and all(kind == 'action' and row['sequence'] == i for i, (kind, row) in enumerate(recovered)), 'Original checksum/source/ID/sequence recovery unchanged')
            try:
                duplicate = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError as error:
                require(error.errno == errno.EEXIST, 'Original no-overwrite guard')
            else:
                os.close(duplicate)
                raise ValueError('Existing replay file unexpectedly reopened')
            tail = root / f'pair{pair}-{variant}-incomplete.journal'
            tail.write_bytes(payload[:-1])
            incomplete = list(authority.stream.iter_journal(tail, b, len(payload), 64))
            require(len(incomplete) == 64 and incomplete[-1][0] == 'failure'
                and all(kind == 'action' for kind, _ in incomplete[:-1]), 'Original63-action recovery and typed incomplete final frame retained')
            sample = {'pair': pair, 'variant': variant, 'setup_ns': setup_ns, 'append_fsync_ns': sum(action_ns),
                'whole_replay_ns_including_setup': whole_ns, 'per_action_ns': action_ns,
                'actions': acked, 'bytes': len(payload), 'path': str(path), 'payload_sha256': hashlib.sha256(payload).hexdigest(),
                'recovery_actions': len(recovered), 'incomplete_recovery_actions': len(incomplete) - 1, 'no_overwrite_guard': True}
            samples.append(sample)
            current[variant] = sample
            require(sum(p.stat().st_blocks * 512 for p in root.iterdir()) <= 16 * 2**20, 'At most16 MiB retained filesystem allocation')
        paired.append({'pair': pair, 'order': list(order), 'append_ns': current['append']['whole_replay_ns_including_setup'],
            'keep_size_ns': current['keep_size']['whole_replay_ns_including_setup'],
            'whole_replay_gain_percent': 100 * (1 - current['keep_size']['whole_replay_ns_including_setup'] / current['append']['whole_replay_ns_including_setup'])})
    return {'status': 'RETAINED_PREFIX_STORAGE_REPLAY_COMPLETE', 'samples': samples, 'matched_pairs': paired,
        'median_paired_whole_replay_gain_percent': statistics.median(p['whole_replay_gain_percent'] for p in paired),
        'required_per_action_fsync_calls': 512, 'automatic_promotion': False,
        'scope': 'CPU filesystem append/allocation screen of the same64 represented frames, with per-action fsync preserved. Setup cost included. No materialization, native generation, summary, full attempt, q/policy/learner, training quality or complete-cycle throughput measurement.',
        'qualification': {'native_math_changed': False, 'required_durability_relaxed': False, 'full_cycle': False, 'performance': False, 'numerical': None, 'genuine_learner_updates': 0},
        'next_decision': 'Consider a source-reviewed allocation-only candidate only if gain survives reversed-order pairs and setup cost; then verify the original request lifecycle and recovery on retained fixtures before any separately admitted episode.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    authority.require(args.run and not args.output.exists(), 'Default off and append-only output')
    authority.require(os.sched_getaffinity(0) == {21} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Only CPU21; no GPU')
    authority.require(resource.getrlimit(resource.RLIMIT_AS)[0] <= 2**30, 'At most1 GiB AS')
    authority.require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'One math thread')
    signal.alarm(85)
    started = time.monotonic()
    result = {'schema': 'grpo31_prespecified_keep_size_storage_replay_v1', 'created_utc': datetime.now(timezone.utc).isoformat()}
    try:
        result.update(replay(authority.read_small(args.plan), args.output.with_suffix('.scratch')))
    except Exception as error:
        result.update(status='RETAINED_FIRST_STORAGE_REPLAY_FAILURE', error={'type': type(error).__name__, 'message': str(error)}, automatic_promotion=False, complete_cycle=False, performance=False)
    result['resources'] = {'CPU_affinity': [21], 'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'wall_seconds': time.monotonic() - started, 'GPU_jobs_dispatched': 0}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'resources')}))
    raise SystemExit(0 if result['status'] == 'RETAINED_PREFIX_STORAGE_REPLAY_COMPLETE' else 1)


if __name__ == '__main__':
    main()
