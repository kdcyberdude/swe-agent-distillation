"""Append-only correction to the actual actor queue artifact directory."""
import ast
import hashlib
from pathlib import Path

ORIGINAL_PATH=Path(__file__).with_name('grpo31_actor_gpu5_readout_resume_20261008.py')
ORIGINAL_SHA='8589cc6ba9af5f7f236907f7ea2f8b848d79b6dd71d8c5c31bfb62f5e819c0d3'
raw=ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest()!=ORIGINAL_SHA:raise ValueError('Frozen actor reader v1 changed')
_tree=ast.parse(raw);_changes=0
OLD='benchmarks/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_phase_resume_20261008_v3'
NEW='benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_phase_resume_20261008_v3'
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value==OLD:
        node.value=NEW;_changes+=1
if _changes!=1:raise ValueError('Exactly one artifact-root correction required')
exec(compile(ast.fix_missing_locations(_tree),str(ORIGINAL_PATH),'exec'),globals())
