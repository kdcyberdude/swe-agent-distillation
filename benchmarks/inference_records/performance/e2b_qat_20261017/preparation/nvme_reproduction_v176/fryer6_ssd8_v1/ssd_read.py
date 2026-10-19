"""Read-only direct I/O on eight separate 64 GiB ranges of the affected SSD."""
import json
import subprocess
import sys
import time


def commands(seconds):
    if seconds not in (30, 60):
        raise ValueError('Use a bounded 30/60 second read')
    return [['/usr/bin/timeout', '-k', '2', str(seconds), '/bin/dd',
             'if=/dev/nvme0n1', 'of=/dev/null', 'bs=1M', 'count=65536',
             'skip=' + str(i * 65536), 'iflag=direct', 'status=progress'] for i in range(8)]


if __name__ == '__main__':
    children = []
    try:
        print(json.dumps({'event': 'direct_read_start', 'unix': time.time()}), flush=True)
        children = [subprocess.Popen(command) for command in commands(int(sys.argv[1]))]
        results = [child.wait() for child in children]
        print(json.dumps({'event': 'direct_read_end', 'unix': time.time(), 'returncodes': results}), flush=True)
        if any(code not in (0, 124) for code in results):
            raise RuntimeError('A direct read failed')
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=3)
