"""Keep GPU admission/completion receipts local and quiet."""
import subprocess,sys
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
label,stage=sys.argv[1:]
assert '/' not in label and stage in ('admission','completion')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
with (root/('gpu-queue-'+label+'-'+stage+'.json')).open('w') as out:
 subprocess.run([str(lab/'benchmarks/.venv/bin/python'),str(lab/'benchmarks/training_perf/gpu_queue.py'),'status'],stdout=out,stderr=subprocess.STDOUT,timeout=30)
