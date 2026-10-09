# Captured-native gQ row streaming reader: source handoff

Source verification passed; the retained-payload scan remains held for root source/cost admission. No Torch, CUDA, GPU work, actual admission, or retained tensor/reference payload read was performed to prepare this reader.

The immutable preparation is `sft31-current-attention-reference-accuracy-resume-20261010-preparation-v1.json`, SHA256 `0f6b2d08ed25986aedb5184a66489f8772b59037b22ee2926b8354fd41066210`. The reader is `reader-v1.py`, SHA256 `c310a284784406104341574584f4fda777439fdd1ed47ee0d58159b68533c70e`; its source proof is `source-proof-v1.json`, SHA256 `3c050e8c93473afbb87a767bc429edb2bc37e03f5ff652eeff94ebd1450e3a7b`. All filenames use the same prefix.

The nine focused synthetic checks covered complete single-pass hashes, represented gQ hashes, canonical row IDs, exact-zero and nonzero failures, malformed headers, provenance drift, nonfinite values, the shared read ceiling, and 520 failures with a deterministic 512-ID selection. They passed in 0.0542 seconds on CPU44, one math thread, AS512MiB. Actual small provenance joins read 143,239 bytes; actual retained payload bytes were zero. NumPy 2.2.6 was used for synthetic FP32 statistics; Torch was not imported.

Stage1 reads the four declared complete files once, including headers: 945,686,448 logical bytes. Only native BF16 gQ and retained FP32 gQ are numerically decoded, in paired 64-row chunks. Header reads are bounded to 64KiB per file; the shared ceiling is 1GiB and the output ceiling is 1MiB. Canonical file coordinates are [B,H,T,D]; the original captured live strides remain separately checked metadata. Full-file SHA256 and represented native gQ SHA256 checks happen in the same sequential pass. Other tensor payload bytes are hashed and discarded without numeric decoding.

The unchanged row threshold is 0.01. Exact reference-zero rows require exact native zero. Count every failing row. Retain at most 512 IDs per kind: zero-reference violations first, sorted by difference norm; then nonzero failures sorted by relative L2, with ascending coordinates resolving ties. Zero-reference relative L2 is null. Report truncation explicitly; a truncated selection is incomplete. The FP32 summation-sensitivity marker is diagnostic, not a new tolerance, a certified error bound, or permission to waive a failure.

This cohort is captured native control update1. These IDs cannot be substituted for strict4/private32 IDs or their five failing global rows. Numerical, pilot, broader quality, performance, and hardware-limit qualification remain false for every outcome. Stage2 higher-reference generation is outside this reader.

Root must prepare the exact `admitted-plan-v1.json` by cloning the frozen preparation, changing only `default_off=false` and `dispatch_allowed=true`, and adding `reader_source` and `root_cpu_admission` pinned references. Each reference has `path`, `sha256`, and `bytes`. The pinned root admission JSON must contain `source_review_passed=true`, `reviewed_reader_sha256` equal to the reader hash, `stage1_payload_scan_admitted=true`, `head_screen_cost_allows_reference_audit=true`, and the assigned integer `CPU`. Preserve every other preparation field and the actual head-screen cost decision. No actual scan is authorized by this guide.

After separate root admission, use the preparation's assigned CPU, one math thread, AS512MiB, and a 120-second whole-reader deadline. The exact result path must be fresh. The held command is:

```sh
taskset -c 43 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-reference-accuracy-resume-20261010-reader-v1.py --run --plan /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-reference-accuracy-resume-20261010-admitted-plan-v1.json --output /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-reference-accuracy-resume-20261010-result-v1.json
```

Invocation without `--run` exits default-off before NumPy or payload reads. Any hash, provenance, finite, header, budget, or runtime failure leaves qualification false, retains a fresh incomplete failure report when possible, and exits C1. No GPU rerun, automatic dispatch, higher-reference computation, or promotion follows from this source packet.
