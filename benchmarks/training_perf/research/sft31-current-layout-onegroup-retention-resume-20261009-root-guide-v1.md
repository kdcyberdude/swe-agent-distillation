# Held original-arithmetic one-group cache operation

This is a cheap forward/preparation cache regression on retained represented BF16 input. It does not qualify complete input-VJP, replace dense frozen FSDP shards, train a model, measure MFU/DRAM/PCIe utilization, or meet the sustained >50% useful-MFU goal. The separate structural route still needs an exactly joined original dense-W/incoming-gradient/VJP fixture. No full training should follow solely because this130MB micro-operation is faster; it must first support a structural intervention with substantial plausible whole-update gain.

The selected original layer4 gate/up group is N43008,K5376: I32 packed115,605,504B plus BF16scales14,450,688B, total130,056,192B. It ties59other eligible groups in current scalar request volume; original retained GPU1 forward/prepared witnesses make this the cheapest concrete validation. The represented fixture is original v.X[1,2047,5376], tiles1024/1023, not current update6 input values.

Both arms use the exact current qualified immutable CPU-input layout helper and original nativeMarlin forward/preparation. Three original release demands each contain four original forwards:12calls. Control misses3/hits9 and logically requests390,168,576 input bytes; candidate misses1/hits11 and logically requests130,056,192. These are source/cache ledger bytes, not measured wire traffic or bandwidth. The existing guarded packed-retention context is reused unchanged. Exact checkpoint path/stat/header, ordered key, device, object/version/shape/stride/offset, original current-layer cap, one-group bound, cleanup and complete-source inverse stay gated.

The op compares both arms against the four original Y/prepared byte witnesses, then performs one control/candidate/candidate/control timing block. Both arms start with a cold GPU packed cache and the same warm original CPU group. Timings include native preparation, allocation,12forwards, release demands, update clear and matched synchronization. Setup/import/fixture hashing and proof hashes are outside the timed intervals but inside the60s whole-worker cap. Stop after the first pair if candidate is at least1.2times slower. No automatic retry, extension or new reference GEMM.

## Hard cost and ownership

Root admits exclusive physicalGPU1 UUID GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67 under inherited LAB shared/GPU1 exclusive leases. GPU6 remains outside this work. One queue CPU, all math libraries one thread; RAM4GiB, GPU NVML2GiB, Torch allocator1.75GiB, worker60s, queue90s, active stage20s. The worker starts its60s timer before fresh source pins and full654,892,072B original fixture hashing. It reads only selected checkpoint projection payloads through the original native code. A timeout or resource violation is a closed diagnostic failure; it must not trigger training just to populate the report.

The237-entry34,842,532B source registry is the union of already-pinned original-operation and exact qualified current-cache source closures, plus this new packet's small files. Root must freshly validate the declared source registry before admission; source preparation reused inherited large declared hashes without reading any >4MiB source, fixture/model/tensor/archive/trace payload, or framework. Parent owns queue eligibility and exclusivity. The source proof's ru_maxrss is the exec host's inherited high watermark; the contemporaneous /proc VmHWM sample and AS cap are reported separately.

## Exact root installation

All files share prefix `sft31-current-layout-onegroup-retention-resume-20261009-` in this directory. Keep frozen worker/helper/native bytes unchanged.

1. Review `preparation-v1.json`, `manifest-preparation-v1.json`, `source-proof-v1.json` and current qualification/selection pins. Create a NEW root-review JSON with its exact SHA.
2. Create `admitted-plan-v1.json` as an exact held preparation copy, changing only `default_off=false`, `dispatch_allowed=true`, and source map; add `root_source_admission={path,sha256}`. Its source map is held map + preparation SHA + root-review SHA.
3. Create `manifest-admitted-v1.json` as an exact held manifest copy, flip the two flags, and set its source map to admitted-plan source map + admitted-plan SHA. Keep exact label/command/caps. Enqueue through existing root queue admission on physicalGPU1; no direct worker dispatch by this agent.
4. After actual C0 closure, inspect cheap startup/operation/cleanup and queue receipt. Create NEW CPU root-review JSON, then `CPU-admitted-plan-v1.json` as exact CPU held preparation with only flags/source map changed plus `root_source_admission` and `operation_pin={path: actualGPUAP,sha256}`. CPU source map is held CPU map + CPU preparation SHA + root-review SHA + actualGPUAP SHA.
5. Create `CPU-manifest-admitted-v1.json` from exact CPU held manifest, flip flags and set sources to CPU admitted source map + CPU AP SHA. Root binds CPU44/math1, RAM0.5GiB, reader60s/queue90s. Do not bind to the completed GPU worker's CPU by inference. CPU readout never imports a framework or reads tensor payloads.

Expected GPU artifacts: pre-framework-startup.json, operation.json, cleanup.json, actual job/launch/receipt. Expected CPU result: `sft31-current-layout-onegroup-retention-resume-20261009-result-v1.json`. Its only positive outcome is PROVISIONAL_FORWARD_CACHE_GAIN with exact original forward/prepared/lifetime regression; the original six-update gradient/state/performance gate remains separate before any best configuration. Fresh numerical/pilot/broader/completeVJP/MFU/BW/physics qualification remain false.

## Cheap verification completed

Parsed both executable sources; called both actual default-off CLIs; exercised the actual reused packed-context with fake immutable operands across the12-call/3-demand lifecycle; verified control3miss9hit/candidate1miss11hit; rejected changed ledger bytes and a real cached version mutation; confirmed method/cache restoration even after failure; verified the current helper's entire native-source inverse. All checks used CPU44/math1 and no framework/GPU/fixture/model/tensor/archive calls. These are preparation checks, not actual operation qualification.
