# Sustained600s: actual closure and provisional timeline decision

The root-authorized CPU46 pipeline passed in8.786188s. Seven nonblocking existing-lock probes passed and were immediately closed. One current/unique-archive source pass and one complete351,104,240B terminal/six-state stream closed all source/runtime/ancestor-lease/UUID/count/cap/cleanup and saved-state gates. The actualN is65: original discarded warmup/reset followed by65genuine continuous Adam updates, batch0..5 cycling through10full epochs plus first5batches. All1320 recorded Adam step scalars equal65, all220 terminal/six880-tensor state extents are finite, second moments nonnegative and the full terminal matches ordered local shards. No second payload pass or model/reference/scoring execution. Failed old accounting/readers remain immutable.

The complete common productive interval is607.346343139s for638,353input/25,659target tokens and78,340,703,540,903,936useful original-model FLOPs. Average useful MFU is11.4748257333% against the canonical1,124,100,000,000,000dense-BF16 FLOP/s sum. This is below25%; a completed600s interval does not mean the target is reached. Board energy979,248.8067666957J and1612.340006372W cover all six boards with1.0coverage and no sampling errors. Whole child634.080870278s and outer queue640.193709967s are separate scopes. Setup/warmup/export lie outside productive timing; checks, stalls and int64 stop controls lie inside. DRAM/PCIe/P2P rates remain unknown.

The actual accounting retains59 overlapping seven-update windows, each at least60s and actually64.002188768–67.152811742s. Their useful MFU range is11.2350223502–11.6883707405%. These are update-aligned diagnostics, not300s windows, independent trials or broader stability qualification. All59 original records and64 inter-update gap values are retained verbatim in the observation. Rank0 recorded gaps total1.036214s (median12.475ms, max41.205ms),0.17061336% of the common interval; they do not include synchronization/NCCL/CPU wait inside updates and do not establish a cross-rank critical path. For the same useful numerator,25% would require278.767737891s instead of607.346s. Removing only these recorded gaps cannot close that gap; it is not a physical hardware ceiling. Root selects the next compute/layout/synchronization experiment from affected-operation qualification and retained complete-update profiling.

Logical read counters: helper source/archive+metadata67,501,045B; runtime metadata/source6,286,768B; finite metadata/source2,472,342B; saved-state payload351,104,240B; sum427,364,395B. These are actual logical reads, not physical disk traffic. Runtime reader child0.117317s and finite child8.526776s; one finite pass only. The subsequent compact observation joins already-saved metadata, without registry/archive/tensor rereads.

No matched timing control, numerical qualification, fresh/reusable saved-endpoint pilot, broader quality, time to equivalent quality, qualified25% milestone or hardware-limit evidence was earned. All qualification flags remain false. The600s repeated-corpus measurement is its own provisional cohort, separate from batch0 and original6 historical timing. Baseline/cumulative gain stay unknown. Original useful work excludes extra replica/padding/decode FLOPs; this is not measured MMA occupancy.

Frozen observation `sft31-current-ten-minute-sustained-resume-20261010-closed-observation-sustained-v1.json`,23,857B SHA`fd71a8dec4a296fb991bc130704ea1b20e9cd181f1bb2c8f2e56d544643f1ee7`. `performance.candidate` copies exact common measured fields and explicitly marks mean-update/target-throughput/tokens-per-joule ratios as derived; actual job and queue receipt bind the timeline's date axis. Existing generic builder contract accepts it (finite throughput and mean_update_seconds). Pilot false plus throughput_comparable=false prevents a qualified-best step. Root owns catalog/status/PLAN/browser updates; none were edited here.

```json
{
  "path": "benchmarks/training_perf/research/sft31-current-ten-minute-sustained-resume-20261010-closed-observation-sustained-v1.json",
  "required_sha256": "fd71a8dec4a296fb991bc130704ea1b20e9cd181f1bb2c8f2e56d544643f1ee7",
  "recipe": "large_sft",
  "cohort": "Current sharded MLP/GPU activations / repeated original6 corpus /600s common clock (candidate-only)",
  "pilot_quality": false,
  "throughput_comparable": false,
  "note": "607.346s/65 genuine Adam updates; actual source/runtime, sampled six-board energy and one complete finite-state pass closed. Observed11.4748% below25% useful MFU target. Repeated-corpus cohort; numerical/pilot/controlled-speed/broader/sustained qualification held. No comparable baseline or percentage gain."
}
```

Actual frozen closure refs:

- Pipeline sustained-helper-v1-closed-readout.json:9,411B SHAa8a8eff9a1cd07df9f2e2a2339938dffdaa9a1aaba3cd9d9d94fdd7fc88cd25d.
- Runtime sustained-helper-v1-runtime-result.json:41,909B SHA9bfc34abd94d7c7f4e4f94fa991e5923c06f2e5c1dff819c3f6d1d55963799da.
- Finite sustained-helper-v1-finite-result.json:1,266,363B SHAfaec4b65afd5496e155060c6fe2e25a948c77e06279f57f844df4cb268b5c3a4.
- Sources sustained-helper-v1-source-closure.json:6,204B SHAa0f69691d50c4f825612db663e13dae7965ad239ccf66bb71465b74fd18961b9.

Actual command exited0:

```sh
taskset -c46 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python benchmarks/training_perf/research/sft31-current-ten-minute-sustained-resume-20261010-sustained-postrun-helper-v1.py --run --root-review benchmarks/training_perf/research/sft31-current-ten-minute-sustained-resume-20261010-root-sustained-pipeline-review-v1.json
```

Root authorization SHA3de8b9b5747e675710e1818bbfaa6bf9d5c61ed715bc40f726b189f431223d95. Per-reader actual commands/exit/UTC/wall receipts are pinned in the observation; no timestamps inferred from filemtime. No GPU, queue, source/prep, AP/MF or service mutation.
