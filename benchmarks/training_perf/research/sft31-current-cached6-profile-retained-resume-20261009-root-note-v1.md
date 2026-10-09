# Current cached6 retained profile recovery

The failed observer run produced all six complete raw traces. Read them once on CPU44/math1, with a 1GiB address-space cap and 180s alarm: 164.303s, peak RSS449.94MB. No framework, GPU, model/checkpoint payload or source archive was read. Each trace was hashed while streaming; only one rank's selected events was decoded at a time.

Use [decision-v1.json](sft31-current-cached6-profile-retained-resume-20261009-decision-v1.json) for the compact next decision (SHA48be97b8c2443a1427a423483082962d27915c46ba8d05eb2394eb2f472c10ad). The full retained readout is [result-v1.json](sft31-current-cached6-profile-retained-resume-20261009-result-v1.json), SHA7180c3f0e2f6394e8b0ba02640f797ca0494f33331af285dc32b5e0b2c009f69; six separate rank readouts are also retained. Their source pin binds the actual one-pass reader.

| Rank | Complete update s | CPU input layout s | Layout overlapping no tracked GPU work s | Non-NCCL kernel union s | NCCL kernel union s |
|---|---:|---:|---:|---:|---:|
|0|43.441|26.900|9.766|6.090|27.471|
|1|43.489|23.528|6.817|6.071|30.441|
|2|43.421|26.740|9.815|7.509|24.281|
|3|43.421|27.563|20.398|8.090|7.776|
|4|43.460|25.465|8.472|6.790|26.674|
|5|43.465|26.531|9.139|6.513|26.828|

The exact pinned `_cpu_input_layout` reads immutable packed/scales checkpoint views, concatenates and transposes them into contiguous CPU input orientation. The current cache clears on every layer transition. This repeatedly rebuilds bytes that do not change during training. Prioritize a bounded immutable-layout reuse/pretransposition candidate; preserve tensor representation, native repack arithmetic, FSDP scheduler/streams and optimizer. Native preparation34.38–35.17s contains layout work; do not add those intervals. Overlap is observed concurrency, not an estimate of removable time. NCCL residency includes waiting and does not measure riser wire saturation. Rank3's very different residency suggests arrival/trace attribution requires care, not that its board has reached a limit.

The recovered labels retain rank/update6/phase/ordinal/module name/class. Startup, original seven ancestor leases, row-only initializer and current native cache failure receipts join the actual plan. All six executed SFT hashes match522f3312ca83417c0540bf1d16fa70fa72d3073d253fd5421f02861b2233a7b6; the actual fake exporter independently recomputed this same observational source. Full autograd/indirect ownership was not recovered. Direct launch/source event coverage is roughly35%; no95% attribution gate is earned. The zero leaf-bound `_backward_prefetch` metric reflects a restrictive leaf binding, not proof that prefetch was absent. Exact prefetch overlap and cross-rank clock uncertainty remain unknown; native trace clock metadata is retained but the bracketed realtime/monotonic anchors were lost.

Failure: first observed local rank4, followed by the same `NameError: json` on all ranks, after raw trace export and before companion serialization. Missing: per-call tensor metadata/properties/FSDP FQN/state, observer clock anchors/write durations, the persisted update6 row, final Adam/adapters state and aggregate result. Rank row files retain warmup and updates1–5. Existing gradient files represent the first measured update by original source and are not final state evidence; their tensor payloads were not read. Source annotations include the sixth optimizer/final synchronization region, but its persisted optimizer counter/trajectory qualification is missing. The original run, pins and artifacts stay unchanged.

[export-regression-v2.json](sft31-current-cached6-profile-retained-resume-20261009-export-regression-v2.json), SHA21dbc6be11f91498a54de6358640f9b29df5947f18abbe56ab5fea1f73517ecf, reproduces the actual v1 failure with a tiny fake profiler and verifies successful v2 scalar export, original method restoration, executed-source SHA and duplicate-export rejection in0.039s. New `sft31_current_cached6_profile_resume_20261009_v2.py` adds the `json` import and explicit helper namespace binding, with distinct held v2 plan/label paths. SHA8889e4d57e77e0646cec842dae897b606f582b5c4cfdc0c7863cc4bbac79b31a. No v2 preparation/admission/job exists. Do not rerun six updates merely to complete this report.

No new best performance, numerical accuracy, pilot/broader quality, time-to-quality or physics claim is promoted. The qualified337.498s child/251.446s loop remains the comparison baseline. Its1.5×/2× targets require112.499s/168.749s saved; one observational update does not establish those savings across the workload.
