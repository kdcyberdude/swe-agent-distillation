"""Bound worker-created files before entering the frozen raw-owner diagnostic."""
from pathlib import Path
import resource
import runpy
import sys


if __name__ == '__main__':
    worker = Path(__file__).with_name(
        'sft31-current-packed-frozen-owner-resume-20261009-one-gate-operation-v2.py')
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 2**20, 4 * 2**20))
    sys.argv[0] = str(worker)
    runpy.run_path(str(worker), run_name='__main__')
