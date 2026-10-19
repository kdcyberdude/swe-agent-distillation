#!/usr/bin/python3
"""Keep the native application alive after a bounded Nsight capture finishes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

WORK = Path('/kaggle/working/nsys_capture')


def write(name, value):
    path = WORK/name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value)+'\n')
    temporary.replace(path)


def forward(signum, frame):
    path = WORK/'target_started.json'
    if path.exists():
        state = json.loads(path.read_text())
        proc = Path(f"/proc/{state['pid']}/stat")
        if proc.exists() and proc.read_text().split(') ', 1)[1].split()[19] == state['start_ticks']:
            try:
                os.killpg(state['pid'], signum)
            except ProcessLookupError:
                pass


if __name__ == '__main__':
    if sys.argv[1:2] == ['--nsys-target']:
        with (WORK/'native.log').open('w') as log:
            target = subprocess.Popen(['/usr/bin/python3', *sys.argv[2:]],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stat = Path(f'/proc/{target.pid}/stat').read_text().split(') ', 1)[1].split()
            write('target_started.json', dict(pid=target.pid, start_ticks=stat[19], at=time.monotonic()))
            result = target.wait()
        write('target_done.json', dict(exit_code=result, at=time.monotonic()))
        sys.exit(result)
    WORK.mkdir(exist_ok=False)
    config = json.loads(Path(__file__).with_name('nsys_config.json').read_text())
    command = ['/nsys/bin/nsys', 'profile', *config['flags'],
        '--output='+str(WORK/'capture'), '/usr/bin/python3', __file__, '--nsys-target', *sys.argv[1:]]
    write('command.json', command)
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    started = time.monotonic()
    result = subprocess.Popen(command).wait()
    write('profiler_done.json', dict(exit_code=result, at=time.monotonic()))
    while not (WORK/'target_done.json').exists():
        if not (WORK/'target_started.json').exists() and time.monotonic()-started > 30:
            raise RuntimeError('Profiler did not launch the native application; retained logs record the failure')
        time.sleep(.1)
    native = json.loads((WORK/'target_done.json').read_text())
    write('wrapper_done.json', dict(profiler_exit_code=result, native=native, at=time.monotonic()))
    sys.exit(native['exit_code'] or result)
