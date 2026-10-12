# Independent refcheck review and corrected immutable successor

Disposition: original refcheck held; corrected successor source/control-flow PASS, runtime not admitted or exercised. The successor is `e2b-grpo-astra-original-cycle-independent-review-resume-20261011-refcheck-v2.py`, SHA256 `4bbc11d9b176854d7501008c652b6ac4e04a444922923325781a8a2e19fddc8d`. Root independent review is still required for this authored correction.

Original findings, retained in result-v1.json and actual-function regression proof-v1.py:

1. `benchmarks/run_one.py:554` ignored post-patch setup.returncode. Its actual verify function could return reference pytest0 and baseline pytest1 even after both setup calls failed. Original refcheck outcomes accepted that pair. Bootstrap's earlier setup is checked, but it does not replace this later post-patch setup check.
2. The original collector validates ownership/resources only during cleanup. `run_one.verify` removes the --rm container itself, so final cleanup can return already_absent without ever verifying actual started image/resources. Original root image-tag checks before/after do not identify the actual container's immutable image.
3. CPU12,13 is present in supervisor affinity, Docker creation and Docker compliance. Changing only taskset would fail or preserve overlap. Root's corrected allocation is CPU40,41, not24,25.

Successor preserves original files/readiness/failures byte-for-byte. It checks original SHA and whole-source reversible replacements before compiling a private namespace. Wrapper seams move supervisor to40,41 and install two private helpers. Runner seam adds only a postpatch_setup failure before pytest when setup exit is nonzero. Docker helper source changes only cpuset creation/compliance to40,41. container_owned and cleanup_containers remain the exact original functions. The collector preserves original pre-create intent and serial cleanup, then requires a single full64-hex Docker CID, immediately inspects it, applies unchanged ownership checks, verifies returnedCID==inspectedCID, records actual image/resources and requires the exact root image and bounded resources before bootstrap/test receives the container. Nonzero create, timeout, inspect failure and foreign ownership all fail before grading. Original per-arm finally uses retained intents for owned cleanup. Unknown/foreign ownership is never permission to remove.

Nine successor control-flow cases pass using the actual successor/extracted runner/helper functions with fake Docker/process leaves: setup failure before pytest, preserved reference0/baseline1 success, actual start, wrong image, wrong CPUs, foreign container, timed-out create, nonzero create and inspect failure. Foreign and uninspectable containers trigger no rm. A failed or timed-out create with a genuinely owned existing container is removed by unchanged cleanup. Actual Docker/kernel behavior, delayed daemon create after a killed client, and signal-killed Python finally cannot be proved by these tests; root must reconcile retained exact intents after terminal timeout and never infer all containers drained from an absent result. No Docker/process/GPU actions or snapshot/model/tensor reads occurred in review.

Current exact refcheck source/metadata union140,534B was hashed independently. Mounted setup.py and pin_fastapi.py are pinned and read-only in original Docker argv. Their code is static under source pins; mutable workspace installation behavior remains the original bootstrap. Exact TRAIN #5 fastapi_14301, original task base972a967d5d3fa24d450637c36c6b7ad1f1d8c1b6, imported HEADfde8c5788b6d02a8211d15caad03de1ed0ce1e3c, upstream tree31b61c8391894f850a7d0b78dbb9b344a8d1584d, source-pinned upstream evidence and snapshot SHA are unchanged. Both actual fresh reset witnesses remain required. Reference patch is used only in isolated grader workspace; baseline receives empty patch; neither is supplied to policy. Original targets/exclusions/pytest/grader are unchanged. Exact historical calibration remains lineage, not current runtime evidence.

## Scheduling and bounded resources

SERIALIZE this refcheck with the controlled small-SFT600s comparison. Small-SFT PREP reservesCPU0–25 and208GiB, so an additional9GiB exceeds the209GiB aggregate. CPU40,41 is disjoint but does not resolve RAM/storage contention. Do not perform snapshot hashing/extraction/testing during that controlled interval. It is also disjoint from large-SFTCPU0–23, but any overlap still requires explicit root memory/storage comparison review; this packet does not admit overlap.

Root budget: supervisor1GiB plus one original Docker8GiB, at most2Docker CPUs40,41,pids256,540s work deadline,600s outer cutoff plus60s termination reserve; GPUempty. Disk16GiB is separate root-admitted quota/headroom, not enforced by this worker; original1GiB per-file cap remains. Snapshot content hashing222,669,293B and two fresh compressed extractions require additional disk bandwidth and uncompressed space. Source verification precedes Docker. Root must independently enforce aggregate host/disk budget and complete process/container cleanup on timeout.

## Minimal root sequence after independent correction review

Read current image identity, without inferring it from historical calibration:

```sh
timeout 5s /usr/bin/docker image inspect gemma-swe-sandbox:public --format '{{.Id}}'
```

Then, outside the controlled training interval, in a root-enforced supervisor1GiB/output16GiB budget with a fresh existing output-parent directory:

```sh
taskset -c 40,41 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_OFFLINE=1 UV_NO_CACHE=1 GRPO_LAB_BOUNDED_DOCKER=1 E2B_ORIGINAL_K6_ROOT_REFCHECK=1 timeout --signal=TERM --kill-after=60s 600s uv run --no-project --offline /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-grpo-astra-original-cycle-independent-review-resume-20261011-refcheck-v2.py --root-run-refcheck --successor-sha256 4bbc11d9b176854d7501008c652b6ac4e04a444922923325781a8a2e19fddc8d --readiness-sha256 5ecc49cbca858982db624e60bd6377d3c626e51975c7d99917bd0268f9878832 --expected-image-id <CURRENT_ROOT_IMAGE_ID> --output <ABSOLUTE_CREATE_ONLY_OUTPUT>
```

Require refcheck.json passed, both reset witnesses, exactly two retained started-container receipts with actual current image/resources40,41, reference pytest0/baseline pytest1 and no exclusions, exact root command/source pins and final owned cleanup. A failed stage is failed/unknown, never a successful fixture. This supporting receipt does not mint full-cycle authority or bypass the original registry's large reference/hash prerequisites. Genuine K6/update/export/reload/quality and25% remain unearned.
