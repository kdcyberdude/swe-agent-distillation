import hashlib
import os
from pathlib import Path
import sys
worker=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-worker-v2.py')
raw=worker.read_bytes()
assert len(raw)==15340 and hashlib.sha256(raw).hexdigest()=='d768d4a3ac9fe4fb2b317530e5a29776565609a22cc087f57969226775e31dcd'
os.environ['NUMEXPR_NUM_THREADS']='1'
os.execv(sys.executable,[sys.executable,str(worker),*sys.argv[1:]])
