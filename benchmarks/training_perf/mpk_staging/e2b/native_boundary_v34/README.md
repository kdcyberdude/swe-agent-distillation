# Native positions binding correction

V31 stopped during the original v2 runner's warm-up because it read the legacy
runner's `positions` attribute. It completed zero responses and ran no Mirage
model; its original artifacts and independent failure audit remain retained.

V34 changes only observation metadata binding. Each original generated wrapper
provides its actual int64 positions as argument17 or18. Copies borrow that tensor
on the original stream before its native deletion, retain only owned destinations
and scalar pointers, and preserve every original math/control statement. The
final-layer wrapper has no positions argument; selected-layer observation cannot
invent one there. The original layer0/15 weight-pointer binding remains required.

Five CPU observation cases and four CPU terminal-retention/binding cases pass. Nine actual
pinned-image source hashes and the frozen controller/config/reference checks pass.
The GPU1 queue diagnostic preserves original B6/B1/B1/B1 history, 335-token target,
512-token natural limit, seeds and every numerical gate. It is queued; actual
token/capture replay qualification remains open. No automatic GPU successor.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_boundary_v34 -p 'test_*.py' -v
```

Run `audit.py` with the same CPU environment only after the queue's authoritative
terminal receipt exists. It verifies the V34 label, bundle, output directory and
terminal receipt identity before retaining anything. A stale V31 candidate path
was caught and corrected before actual closure; the failing regression and old
auditor are retained. The actual auditor now waits on the exact V34 receipt and
cannot substitute an earlier terminal attempt. It performs no GPU work.
