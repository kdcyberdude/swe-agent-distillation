"""Correct one narrative count; preserve all earned v1 numerical metadata."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
OLD=HERE/'e2b-softmax-probability-retention-resume-20261008-feasibility-v1.json'
OUT=HERE/'e2b-softmax-probability-retention-resume-20261008-feasibility-v2.json'

began=time.monotonic()
assert sorted(os.sched_getaffinity(0))==[46] and not os.environ.get('CUDA_VISIBLE_DEVICES')
assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
original=json.loads(OLD.read_text());value=copy.deepcopy(original)
m=value['actual_memory_budget']
assert [m[str(r)]['conservative_P32_count_all_batches'] for r in range(6)]==[1,2,0,1,0,1]
assert [m[str(r)]['conservative_pair_count_all_batches'] for r in range(6)]==[0,1,0,0,0,0]
before=value['feasible_new_seams']['P32_P16_pair']
assert 'zero pairs onr0/r2/r4/r5, one onr1/r3' in before
after=before.replace('zero pairs onr0/r2/r4/r5, one onr1/r3','zero pairs onr0/r2/r3/r4/r5, one onr1')
value['feasible_new_seams']['P32_P16_pair']=after
assert value==dict(original,feasible_new_seams=dict(original['feasible_new_seams'],P32_P16_pair=after))
value['append_only_narrative_correction']=dict(original_output=dict(path=str(OLD),sha256=hashlib.sha256(OLD.read_bytes()).hexdigest()),
    correction_source=dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    field='feasible_new_seams.P32_P16_pair',before=before,after=after,
    reason='Rank3 worst-batch reservation ledger admits zero complete P32+P16 pairs; original numeric rows were correct and unchanged.',
    numeric_evidence_and_original_CPU_receipt_unchanged=True,
    correction_CPU=dict(affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
with OUT.open('x') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(output=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),correction=value['append_only_narrative_correction'])))
