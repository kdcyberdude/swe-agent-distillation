import os
import sys
from pathlib import Path
import hashlib
os.environ["NUMEXPR_NUM_THREADS"] = "1"
p = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-grpo-inference-fused-gemv-lora-resume-20261011-registered-operation-worker-v1.py')
b = p.read_bytes()
if hashlib.sha256(b).hexdigest() != 'c49b24006fbaf08104b6d9c40933725f55714fdf63af7e1425112d525c93663a':
    raise RuntimeError("Pinned registered worker changed")
sys.argv[0] = str(p)
exec(compile(b, str(p), "exec"), {"__name__": "__main__", "__file__": str(p)})
