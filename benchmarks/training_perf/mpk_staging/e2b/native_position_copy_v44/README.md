# Native observation bounded by actual decode positions

V43's private observer pool reproduces the original335 output exactly. Export
then fails: unfiltered observations count335 copies and end at446, while the
original final useful position is445 and the strict count is334. The failed
attempt and all replies remain retained. Extra native execution after the
useful output is a hypothesis; no extra model work receives useful-work credit.

This attempt keeps native math/IR/cubins/history/sampling/cache unchanged and
retains V43's private pool. Only observation copies change: one Triton kernel
copies native represented BF16 bits and updates integer metadata when armed epoch
is1 and the actual borrowed position is112 through445. It ignores all other
positions, including446. No source tensor or native position is modified. The
same335 target, six finite boundaries,334 counted replays, epoch1 and final445
gates remain binding. The public prompt length and original335 reference must
agree with this fixed range before any model startup.

CPU AST checks preserve all observer logic outside that copy replacement, and
evaluate its actual device predicate over useful/early/late/unarmed positions.
The actual kernel must compile without a GPU for all four widths on SM89/120.
Actual CUDA execution, byte capture and independent closure remain required.
This does not qualify a Mirage operation, full model, quality or performance.
Maximum9 responses, GPU1 only, Docker8CPU/32GiB/270s and queue10CPU/40GiB/400s.
No automatic GPU successor. Actual tensor payloads stay on the artifact disk.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_position_copy_v44 -p 'test_*.py' -v
```
