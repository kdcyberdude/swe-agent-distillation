# Final training, runtime and resource evidence

Closed evidence snapshot; **ID2 startup integration and GPUdense remain pending**. This report makes no full-goal completion, production or checkpoint promotion decision.

## Three explicit engineering deliverables

1. Training works on Gemma4 31B QAT W4A16, frozen base, BF16 rank32 q/v LoRA: six strict update/export/synchronization/original-fresh cycles are verified.
2. Six iterations used six independently reset fresh rollouts each: **36 rollouts, six genuine updates, zero zero-variance skips**. P6 is preserved separately from controlled Step5 diagnostics.
3. Actual same-workload complete elapsed passes the50% target. Latest closed all32/mixed-connections/outerMLP: **3,177.250437s versus8,240.728787s,61.4445% less**, including its failed fresh launch and metadata repair. See the [closed qualifier](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1.json).

All controlled comparisons use original P4/AdamW4/RNG/group5,140calls/48,238actions/24rounds/max8534. All43,827,200 preclip gradient elements, Step5 adapter/AdamW/RNG and original1597token/295action zeroStep fresh checks passed. Native packed Marlin forward retains the accepted dense effectiveBF16 input-VJP/STE and norm surrogate. This is not exact native Marlin differentiation or exact paper model/scale/objective reproduction.

## Runtime and cost comparison scope

| Closed profile | Charged seconds | Less elapsed vs same8,240.728787s BASE |
|---|---:|---:|
| Four streams/shared/MLP cache | 2,918.557090 | 64.5838% |
| Eight streams/async | ≤2,592.828068 | ≥68.5364% |
| Eight/async/outerMLP | 2,893.007361 | 64.8938% |
| All32/mixed connections/outerMLP | 3,177.250437 | 61.4445% |

The eight charge uses a conservative earlier real anchor. Different startup/repair gaps prevent attributing the inter-profile difference to one kernel/stream setting. These are complete update/export/original-fresh comparisons, not serving, rollout collection or whole-campaign speedups.

| Update-only profile | Registered card-hours | Sampled device energy,kWh | Observed sensor interval,s |
|---|---:|---:|---:|
| Eight/async | 3.114599 | 0.542681 | 1,753.834 |
| Eight/async/outerMLP | 3.055286 | 0.443793 | 1,388.635 |
| All32/mixed/outerMLP | 2.856643 | 0.477199 | 1,681.478 |

Card-hours are exact registered update lease bookkeeping. Energy is sparse sampled power integrated only between observed midpoints; no startup/tail extrapolation or whole-host energy. Coverage differs, and GPU5 may include display baseline. **These values cannot establish a full-cycle energy ranking or energy Pareto winner.** NVML activity is not occupancy/MFU.

Original training plus final eight evaluation:1,087HTTPcalls/6,108,875tokens; group1-to-final-evaluation-terminal84,889.31298s; setup-inclusive85,264.128447s. Reserved campaign card-hours remain88.4723–93.8674 because five exact historical registry end timestamps are missing. Later matching manager consumption events do not prove exact lease retirement or GPU busy/context-release time; the original bounds remain unchanged. TEST84 adds103HTTPcalls/578,878tokens,782.333974s collector wall and1.876869registered card-hours. Diagnostics/calibrations/development/busy time are separate, not silently pooled.

## Quality, compaction and families

Internal validation: BASE0/4,P60/4. Prospective internal TEST84: BASE0/2,P60/2; one incident/two seeds, zero retries. No positive quality gain, equivalence or noninferiority is proved; positive gain was not a prespecified acceptance threshold. Report exact negative outcomes and insufficient incident-population uncertainty.

The frozen contract names strict_safe without a Boolean safety formula or mandatory unresolved-case instrumentation. For any strict-safe definition requiring resolved AND safety, all unresolved validation/TEST outcomes force **zero strict-safe successes**. This derived result requires no new heldout run. It does not attest separate safety checks or classify the16 resolved training attempts as safe.

TRAIN5 uses later source-grounded/extractive compaction:38commits/74nonempty intervals, exact rendered catalog and protected failures/risky commands; original all-call/native action/interval gates precede Step. It preserves actor-visible excerpts, not every underlying assertion/optional detail. Older free-prose fidelity failures remain separate.

Frozen prospective familyv3 covers129IDs, quarantines41 and removes known active metadata crossings. It preserves TRAIN5/TEST84 identity and all historicalv2 outcomes; it is not runtime-admitted or retroactive/pristine external-independence certification. Existing internal negative evaluations are not reset.

## Hardware evidence and practical targets

Weighted same-layout BF16/FP32accum attained common-interval references are **1,158.357TF/s** at8192³, **1,039.400TF/s** for1024×21504×5376, and **1,139.697TF/s** for1024×5376×21504. They use actual summed work/common covering time; assignment, counts and duration changed versus equal-work probes, so they do not isolate an assignment-only gain. Shared pinned references are126.598GB/s H2D and108.084GB/s D2H.

Large repeated VRAMcopy logical read+write is~1,527–1,530GB/s on5090 and~919GB/s on4090, with payload rate half. [VRAM evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_hardware_VRAM_copy_actual_reference_v1.json) uses nonalias512MiB buffers/64copies×10event trials; actualDRAM/L2 traffic is unmeasured.

Saved firmware-clock architectural envelopes and conditional source compute/traffic models are distinct from attained rates. Historical source terms cannot be summed into a universal full-cycle Tmin or used as the new model's full FLOP numerator. The actionable target is≥90% of a genuinely matching achieved shape/layout/precision/COMMON/concurrency/assignment reference. No full-current90% target/MFU or literal always100% utilization is claimed.

## Recommendation and completion boundary

Keep unchanged **BASE as quality default** and **P6 as a verified research checkpoint**. Preserve the best recorded short-runtime envelope and newest closed all32/mixed source as controlled options with exact source/ownership gates and fresh unused namespaces. Use the entire unchanged originalV6/factory25 path for long/unqualified groups before fast imports; original balanced32768 serving/full-model backward are proved, newest fast32768 admission is not.

The persistent megakernel and real optional MLP hook are byte-qualified on5090 but slower; keepOFF. Patched-P2P benefit remains unknown; no driver/boot action is authorized here. A generic quality/time/energy Pareto winner is not certified because runtime Step5, six-step P6 quality and unequal sensor windows are different comparisons.

Finish already-owned ID2 original closure/fresh/strict raw-state/fullycharged gates before recommending that startup change; GPUdense needs its own full890-byte/capacity/lifetime proof. ROOT can then finalize this snapshot additively. No repeat of the saved baseline, six-group campaign, original32k or heldout tests is necessary merely to restate closed results. [Machine-readable evidence and exact typed references](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_final_training_runtime_resource_evidence_v1.json) include the archived reproduction handoff; consumed IDs are archival commands, not reusable launches.
