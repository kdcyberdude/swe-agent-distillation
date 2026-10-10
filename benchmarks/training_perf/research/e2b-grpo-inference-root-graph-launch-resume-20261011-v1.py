"""Pinned graph operation entry with the queue math-thread setting."""
import hashlib
import os
from pathlib import Path

worker = Path(__file__).with_name(
    'e2b-grpo-inference-graph-screen-resume-20261011-worker-v1.py')
source = worker.read_bytes()
if hashlib.sha256(source).hexdigest() != 'e9ce6a32e792ed1486c50aa3e3dcd12327fd88b7538137110fdd35a1cf815f34':
    raise ValueError('Frozen graph operation worker changed')
os.environ['NUMEXPR_NUM_THREADS'] = '1'
exec(compile(source, str(worker), 'exec'),
     {'__name__': '__main__', '__file__': str(worker)})
