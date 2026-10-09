"""Held external nsys monitor; no actor launch, GPU call or signal to the actor."""
from __future__ import annotations
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import time

NSYS = '/usr/local/cuda-13/bin/nsys'
MAX_SECONDS = 30
MAX_BYTES = 256 * 2**20
HEADER = struct.Struct('<8sQQQQQQ')
EVENT = struct.Struct('<QQQQQ')
MAGIC = b'G31TRC1!'
STAGES = ('execute_model', 'sample_tokens', 'native_sampler_current', 'raw_logits_d2h',
          'independent_current_score', 'capture_postprocess', 'journal_write', 'journal_fsync',
          'ordinary_validation_D2H_completion', 'manifest_hash', 'raw_record_hash')


def require(test, message):
    if not test:
        raise ValueError(message)


def profile_argv(original_argv, plan):
    require(plan['schema'] == 'grpo31_v5_native_trace_runtime_admission_v1'
            and plan['root_authorized_once'] is True and plan['diagnostic_only'] is True
            and plan['acting_only'] is True and plan['policy_version'] == 'base'
            and plan['max_actions'] == 64 and plan['max_seconds'] == MAX_SECONDS
            and plan['max_trace_bytes'] == MAX_BYTES,
            'Explicit next original ACTING trace authority')
    require(original_argv == plan['original_actor_argv'], 'Exact preserved native model argv')
    # nsys duration is a second independent cap; its actual trigger semantics still need qualification.
    return [NSYS, 'profile', '--session-new=' + plan['nsys_session'],
            '--trace=cuda,nvtx', '--sample=none', '--backtrace=none', '--cpuctxsw=none',
            '--cudabacktrace=none', '--capture-range=nvtx',
            '--nvtx-capture=ACTING_NATIVE_WINDOW@grpo31_v5_native_trace',
            '--capture-range-end=stop', '--kill=none', '--duration=30',
            '--cuda-graph-trace=graph:host-only', '--cuda-event-trace=false',
            '--cuda-memory-usage=false', '--cuda-trace-scope=process-tree',
            '--gpu-metrics-devices=none', '--trace-fork-before-exec=false',
            '--stats=false', '--export=none', '--force-overwrite=false', '--wait=all',
            '--output=' + str(Path(plan['trace_output_base']).resolve()), *original_argv]


def controlled_call(arguments, plan):
    # Commands operate on the exact owned session, never a PID or process group.
    result = subprocess.run([NSYS, *arguments, '--session=' + plan['nsys_session']],
                            capture_output=True, text=True, timeout=10)
    return dict(argv=[NSYS, *arguments, '--session=' + plan['nsys_session']],
                exit_code=result.returncode, stdout=result.stdout[-4096:], stderr=result.stderr[-4096:])


def decode(buffer):
    # Event rows are append-only. Reject any changing snapshot rather than infer it.
    first = bytes(buffer)
    second = bytes(buffer)
    require(first[80] == second[80] == buffer[80] == 0 and first == second,
            'Stable observer snapshot; changing snapshots are retried')
    buffer = second
    magic, pid, began, ended, actions, events, dropped = HEADER.unpack_from(buffer)
    require(magic == MAGIC, 'Actual observer buffer magic')
    require(actions <= 64 and events <= (len(buffer)-4096)//EVENT.size, 'Bounded actual observer counters')
    size = struct.unpack_from('<Q', buffer, 72)[0]
    require(size < 2048, 'Bounded identity metadata')
    identity = json.loads(bytes(buffer[128:128+size])) if size else None
    deadline = began + MAX_SECONDS * 10**9
    rows = []
    for index in range(events):
        stage, position, start, end, ack_before = EVENT.unpack_from(buffer, 4096+index*EVENT.size)
        require(stage < len(STAGES), 'Declared observer stage')
        rows.append(dict(stage=STAGES[stage], position=position,
                         begin_ns=start, end_ns=end, acknowledged_before=ack_before,
                         crosses_window_end=end > deadline))
    return dict(pid=pid, started_ns=began, ended_ns=ended, actions=actions,
                events=rows, dropped_events=dropped, identity=identity,
                stop_reason_code=struct.unpack_from('<Q',buffer,64)[0],
                window_deadline_ns=deadline)


def monitor(plan):
    require(plan['root_authorized_once'] is True and plan['hard_output_quota_verified'] is True
            and plan['actor_lifecycle_source_reviewed'] is True,
            'Root session ownership and hard trace/output quota admission')
    receipt = dict(schema='grpo31_v5_native_trace_controller_result_v1', scope='Diagnostic capture only',
                   actor_signals=0, GPU_calls=0, operations=[], status='WAITING_FOR_ACTUAL_SELECTED_REQUEST')
    require(plan['max_trace_bytes'] == MAX_BYTES, 'Original trace ceiling')
    # Root creates and pins the tmpfs buffer before the original actor epoch.
    fd = os.open(plan['buffer_path'],os.O_RDONLY|os.O_NOFOLLOW)
    stat = os.fstat(fd)
    require(stat.st_ino == plan['buffer_inode'] and stat.st_dev == plan['buffer_device']
            and stat.st_uid == os.getuid() and stat.st_size == 64*2**10, 'Root-owned shared observer buffer')
    buffer = mmap.mmap(fd,stat.st_size,access=mmap.ACCESS_READ);os.close(fd)
    require(Path(plan['trace_output_base']).resolve().parent == Path(plan['quota_directory']).resolve(),
            'Exact admitted disjoint trace output directory')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only external profiler controller')
    require(sorted(os.sched_getaffinity(0)) == plan['controller_CPU_affinity'], 'Root assigned controller CPU')
    original_pid = plan['nsys_owner_pid']
    require(Path(f'/proc/{original_pid}').exists() and
            Path(f'/proc/{original_pid}').stat().st_uid == os.getuid(), 'Live root-owned profiler/session process')
    stat_fields = Path(f'/proc/{original_pid}/stat').read_text().rsplit(')',1)[1].split()
    require(int(stat_fields[19]) == plan['nsys_owner_start_ticks'], 'Profiler PID reuse rejected')
    cmdline = Path(f'/proc/{original_pid}/cmdline').read_bytes().split(b'\0')
    require(plan['nsys_session'].encode() in b' '.join(cmdline), 'Exact owned session in admitted profiler command')
    began_wait = time.perf_counter()
    try:
        while time.perf_counter()-began_wait < plan['controller_max_seconds']:
            if buffer[:8] != MAGIC:
                time.sleep(.01)
                continue
            try:
                snapshot = decode(buffer)
            except ValueError as error:
                if str(error) != 'Stable observer snapshot; changing snapshots are retried':
                    raise
                time.sleep(.01)
                continue
            if snapshot['started_ns']:
                require(snapshot['identity']['invocation_id'] == plan['expected_invocation_id'],
                        'Actual selected request from next owned epoch')
                if snapshot['ended_ns'] or time.perf_counter_ns() >= snapshot['window_deadline_ns']:
                    receipt['operations'].append(controlled_call(['stop'],plan))
                    receipt['stop_requested_ns'] = time.perf_counter_ns()
                    receipt['snapshot'] = decode(buffer)
                    receipt['status'] = 'DIAGNOSTIC_TRACE_STOP_REQUESTED_RUNTIME_BOUND_NOT_YET_QUALIFIED'
                    break
            time.sleep(.01)
        else:
            receipt['status']='NO_SELECTED_ACTING_REQUEST_WITHIN_ADMITTED_CONTROLLER_TIME'
            receipt['operations'].append(controlled_call(['stop'],plan))
        # Do not shut down the session while the original actor is live.
        # Root performs terminal cleanup after verifying actor/cgroup ownership closure.
    except Exception as error:
        receipt.update(status='DIAGNOSTIC_CONTROLLER_FAILED_NO_ACTOR_SIGNAL',error=repr(error))
        # The root's hard quota/nsys duration and original actor ownership remain controlling.
    finally:
        buffer.close()
    receipt['qualification']=dict(performance=False, numerical=None, complete_cycle=False,
                                  genuine_learner_updates=None, equivalent_quality_time=None)
    receipt['elapsed_seconds']=time.perf_counter()-began_wait
    with Path(plan['controller_result_path']).open('x') as stream:
        json.dump(receipt,stream,indent=2)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission',type=Path)
    parser.add_argument('--monitor',action='store_true')
    args=parser.parse_args()
    if not args.monitor:
        print(json.dumps(dict(status='DEFAULT_OFF',GPU_calls=0,actor_launches=0)))
        return
    require(args.admission is not None,'Explicit reviewed admission required')
    plan=json.loads(args.admission.read_text())
    require(plan['schema']=='grpo31_v5_native_trace_runtime_admission_v1','Reviewed trace schema')
    print(json.dumps(monitor(plan)))


if __name__=='__main__':
    main()
