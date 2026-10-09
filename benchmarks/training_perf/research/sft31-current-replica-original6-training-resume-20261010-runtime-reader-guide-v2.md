Immutable reader V2 fixes the actual V1 CPU failure before payload: the retained lease witness predicate uses `pathlib.Path`, while V1 bound only `Path`. The effective reader delta is explicit `import pathlib` and the V2 preparation path. Whole-source inverse to V1 passed. V1 reader, preparation and proof remain unchanged; root retains the failed actual receipt.

The [V2 proof](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-runtime-reader-proof-v2.json) passed39 checks in0.062s. It now invokes the real retained `validate_witness` function on all six completed actual rank/startup/boot/launch/AP metadata witnesses, including the namespace dependency that failed V1. Existing26 tiny real-byte finite/extent/hash/Adam6/default-off tests still pass. This CPU46 source check used one thread,512MiB address space and a30s bound. No actual terminal/state payload, source303 bulk hash, framework or GPU work occurred.

[Reader](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py) and [preparation](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-runtime-reader-preparation-v2.json) remain default-off. Actual runtime is unchanged: CPU47/math1/512MiB/120s;128MiB source/metadata and less than1GiB payload. One fresh pass of the87,681,600B full terminal plus six rank states reads351,104,240B. Every contiguous extent receives finite IEEE-bit checks and represented/whole hashes; all220 Adam step6 scalars perrank and same-pass terminal-to-local-shard byte joins are required. Actual AP/MF/303 current+archived sources, all-six ancestor leases, original warmup/reset/Adam1–6/batches, later LoRA-A gradients,120/720/840/420 restores/counts and resources must close. All qualification flags remain false.

Root creates an exact source/cost review without a CPU AP/MF. Its fields are `source_review_passed:true`, `preparation` equal to the exact `{path,bytes,sha256}` for preparation-v2, `reader` equal to `{path,sha256}` for runtime-reader-v2, and `cost` equal to preparation.runtime_cost. Use:

```sh
taskset -c 47 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py --run --root-review ROOT_REVIEW_JSON --output benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-closed-readout-v1.json
```

Canonical closure and `candidate-terminal-integrity-v1.json` names remain unchanged for pilot V2. After a passing actual reader, root pins closure and derives integrity from its inline `fresh_terminal`, adding the exact `runtime_closure` pin. No second payload read or closure-to-integrity reference is needed. Failure remains a failed CPU receipt, never a fabricated complete closure or a numerical/performance result.

Frozen hashes:

| File | SHA256 |
|---|---|
| runtime-reader-v2.py | d15f8394ed1778241005d5c6c17dd237a6a8ef1ec7fc550fff79be98b0abf937 |
| runtime-reader-preparation-v2.json | 98caa7882ba1426a954174c9470440c65f75d86f3591aafaa7f2f9650b5180c2 |
| runtime-reader-proof-v2.py | 019ddd681ce516c4ce8f53523ebf7e99bab36f8c737e29563fe84fb1de61a128 |
| runtime-reader-proof-v2.json | af80ffb4b29ef77c6481009ae16b414d38b5fcbeeab1652ecdbdca8e609e1d2b |
