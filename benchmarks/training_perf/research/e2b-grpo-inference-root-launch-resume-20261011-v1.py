"""Pinned operation entry with the missing queue math-thread setting."""
import hashlib
import os
from pathlib import Path

worker = Path(__file__).with_name(
    'e2b-grpo-inference-megakernel-resume-20261011-operation-worker-v1.py')
source = worker.read_bytes()
if hashlib.sha256(source).hexdigest() != '1db517ea1018bdc37c64e9506aae0ccb9ba36db369626f10f61cf494e74c0aab':
    raise ValueError('Frozen operation worker changed')
os.environ['NUMEXPR_NUM_THREADS'] = '1'
exec(compile(source, str(worker), 'exec'),
     {'__name__': '__main__', '__file__': str(worker)})
