"""Read-only lease witness for queue controller -> torchrun -> native rank."""
from datetime import datetime
import fcntl
import os
from pathlib import Path

from e2b_sft_critical_path_profile_lease_resume_20261008 import ancestry, process, require


def witness(outer, inner, command, wanted):
    require(outer['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'Current queued boot')
    chain = ancestry()
    queued = [row for row in chain if row['pid'] == outer['pid']]
    launched = [row for row in chain if row['pid'] == inner['pid']]
    require(len(queued) == len(launched) == 1, 'Exact live controller and torchrun ancestors')
    owner, runner = queued[0], launched[0]
    require(owner['state'] not in ('Z', 'X') and runner['state'] not in ('Z', 'X')
        and owner['pid'] == inner['controller_pid'] and runner['ppid'] == owner['pid']
        and chain[0]['ppid'] == runner['pid']
        and owner['pgrp'] == owner['session'] == owner['pid']
        and runner['pgrp'] == runner['session'] == runner['pid'], 'Exact nested launch process identities')
    argv = lambda pid: [x.decode() for x in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')[:-1]]
    require(argv(owner['pid']) == outer['command'], 'Actual queued controller argv')
    shebang = Path(command[0]).open().readline().strip()
    require(shebang.startswith('#!') and len(shebang[2:].split()) == 1
        and inner['command'] == command and argv(runner['pid']) == [shebang[2:], *command], 'Actual exact torchrun argv')
    boot = int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    require(abs(datetime.fromisoformat(outer['started_utc']).timestamp()
        - (boot + owner['start_ticks']/os.sysconf('SC_CLK_TCK'))) <= 5, 'Exact controller launch epoch')
    found = {}
    for entry in (Path('/proc')/str(owner['pid'])/'fd').iterdir():
        try:
            path = os.readlink(entry)
            if path not in wanted:
                continue
            descriptor, target = entry.stat(), Path(path).stat()
            require((descriptor.st_dev, descriptor.st_ino) == (target.st_dev, target.st_ino), 'Exact lease inode')
            info = (entry.parent.parent/'fdinfo'/entry.name).read_text().splitlines()
            locks = [line for line in info if line.startswith('lock:') and 'FLOCK' in line.split() and wanted[path] in line.split()]
            require(len(locks) == 1 and path not in found, 'Unique controller-owned lease descriptor')
            found[path] = dict(fd=int(entry.name), mode=wanted[path], device=target.st_dev, inode=target.st_ino, lock=locks[0])
        except FileNotFoundError:
            continue
    require(set(found) == set(wanted), 'Exact shared lab and all exclusive GPU UUID leases')
    for path in wanted:
        with Path(path).open('a') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            raise ValueError('Controller lease did not exclude a conflicting owner')
    identity = lambda row: tuple(row[key] for key in ('pid', 'ppid', 'pgrp', 'session', 'start_ticks'))
    require([identity(row) for row in ancestry()] == [identity(row) for row in chain]
        and identity(process(owner['pid'])) == identity(owner)
        and identity(process(runner['pid'])) == identity(runner)
        and process(owner['pid'])['state'] not in ('Z', 'X') and process(runner['pid'])['state'] not in ('Z', 'X'),
        'Live ancestor identities unchanged during lease checks')
    return dict(schema='queue_controller_native_rank_lease_witness_v1', boot_id=outer['boot_id'],
        controller_PID=owner['pid'], torchrun_PID=runner['pid'], rank_PID=os.getpid(),
        ancestry=chain, lease_descriptors=found, conflict_probes_blocked=len(wanted), duplicate_lease_acquisition=False)
