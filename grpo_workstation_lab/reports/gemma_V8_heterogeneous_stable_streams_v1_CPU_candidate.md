# Held heterogeneous stable-stream selector

**CPU source candidate; default off; no GPU launch or full-model qualification.**

The scope selects the unchanged reviewed 32-stream backend for physical RTX 5090 ranks **0, 1, 5**, and the unchanged eight-stream backend for RTX 4090 ranks **2, 3, 4**. It copies no forward or backward implementation. Original four-head/query-1024 traversal, FIFO CPU gradient additions, precision, producer waits, tensor ownership and all-stream fencing remain in the frozen leaves.

## Evidence for routing

[The closed component readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_8_vs_32_overlap_CPU_readout_v1.md) measured one B8/C32/B8 triplet per card and case. Global backward elapsed decreased approximately 46–50% on the 5090s; the 4090s were approximately 0.5–2.9% slower. These are component measurements. Selected backward activity overlaps reached 32 on 5090 global but remained eight on the 4090s; this does not establish physical occupancy or a driver cause.

## Interface and gates

`attention_scope(policy, device, *, enabled=False, maximum_sequence_length=None, manifest=None, admission=None, admitted_identity=None, qualification=None)` consumes dictionaries already checked by ROOT's unchanged live/source/allocator gates. Supplied dictionaries cannot earn admission. Identity uses the working CUDA ordinal → PCI bus → NVML verifier: exact rank/physical index, GPU name, NVML UUID, PCI bus and admitted manifest SHA. Torch properties UUID formatting is not authoritative. The manifest must have the exact six-card roster, with its admission digest matching the authoritative identity digest. Unknown devices refuse before importing either backend.

Qualification requires `both_actual_eight_and_thirtytwo_stream_components_qualified=True` and exact closed eight/32 receipt SHAs. The future ROOT source gate must validate those typed receipts and dependencies. This selector does no filesystem/live ownership validation.

Default off and a whole-group maximum above 8767 return the original path before Torch-backed imports or stream creation. Missing/invalid short-group length, nesting and foreign policy configs refuse. All 61 config references must begin original; distinct objects are restored on normal or exceptional exit. Successful closure requires the selected count of distinct handles, actual backward use, complete positive FIFO drains, all fences and cleared state. `require_closed()` refuses active, unused or failed scopes before inspection or Step.

## Focused verification

Six stdlib-only CPU fixtures pass in 0.036 seconds: clean import/default/long paths without Torch; all six mappings with mocked FW/BW/fences; unknown identity/admission refusal; body error restoration/all fences; missing-fence/unused refusal; nested and foreign-config refusal. Mocks verify orchestration, not GPU arithmetic. Existing selected-leaf source hashes match frozen independent reviews. An initial report-assembly KeyError was isolated to an absolute versus relative review-map key; no candidate packet was created before the correction.

## Minimal future integration

Replace only the forthcoming short-runtime attention-scope binding. Pass actual whole-group maximum and existing checked manifest/admission/authoritative rank identity; publish selected count/backend/scope state and call `require_closed()` before inspection/Step. Keep the parent's entire original-factory long dispatch before any fast import, shared-weight creation or allocator selection. Preserve numerical CORE/raw-gradient/state/fresh-reader gates and add explicit per-rank count semantics; old eight-stream proof cannot qualify the new profile.

**Runtime held.** A ROOT-reviewed profile must preserve both exact `cudaMallocAsync` aliases and actual backend attestation. The normal 32-stream component peak was 8.3125 GiB under its separate 12 GiB diagnostic cap: neither eight-stream capacity nor unchanged full-model budgets are inherited. Full-model gradients/loss/norm/native audit, adapter/AdamW/RNG/export, original fresh restoration, memory/reserves and complete charged time remain required. No optimized-32768, production, universal physical optimum or full-cycle speed claim.
