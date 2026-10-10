"""Exact operation-worker exec with one additional math-thread cap."""
import hashlib
import os
from pathlib import Path
import sys

worker=Path(__file__).with_name('e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-worker-v1.py')
raw=worker.read_bytes()
if len(raw)!=14154 or hashlib.sha256(raw).hexdigest()!='b8152e33cf8e07af29a562d4e30ff5f065f4efe15cf86f9ab02bb557e79b9987':
    raise ValueError('Frozen original operation worker')
os.environ['NUMEXPR_NUM_THREADS']='1'
os.execv(sys.executable,[sys.executable,str(worker),*sys.argv[1:]])
