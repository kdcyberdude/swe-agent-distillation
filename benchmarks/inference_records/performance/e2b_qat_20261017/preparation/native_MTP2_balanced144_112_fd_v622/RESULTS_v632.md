# Fixed-global-load unequal replica lanes

The GPU screen and independent CPU624 closure both exit0. The original
480-second warmup and120-second measurement remain. Six native MTP2 engines
use actor lanes `[144,144,112,112,112,144]`, totaling the same768 as the
uniform128 control. Max sequences144 accommodates the larger first offer.
Checkpoint/QAT, BF16 state, native verifier, graph640, token budget32768,
memory fraction.97, watermark.03, initial14K compaction and APC remain fixed.
All34 executable actor helpers are unchanged. The audit verifies the actual
lane vector, source snapshots, original initial-load checks and zero
full-campaign preemptions, context failures and task errors.

|120-second readout|Unequal144/112|Uniform128 control|
|---|---:|---:|
|Native-step useful BF16-reference MFU bounds|38.505–39.064%|48.659–48.948%|
|Native-step uncached prefill tokens/s|73,392.950|97,215.875|
|Sampled generation tokens/s|15,964.808|16,408.200|
|Fully contained-call uncached prefill tokens/s|50,546.850|68,318.808|
|Fully contained-call output tokens/s|5,176.292|5,448.267|
|Summed mean board power,W|2,604.172|2,943.238|
|Observed six-board energy,J|312,500.670|353,188.589|
|Aggregate DRAM read/write,GB/s|1,939.549 /514.608|2,123.614 /599.541|
|Observed APC token hit fraction|56.310%|41.817%|

The control is `native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache`.
Native-step and completed-call estimators cover different work boundaries;
sampled generation includes native serving work and is not equivalent to
completed actor output. APC uses fully interior Prometheus scrapes and reports
token hits/queries. It is neither a request hit rate nor an exact full-window
counter. Cached tokens receive no executed useful-FLOP credit.

This is a valid negative MFU screen. Different actor trajectories, physical
cache reuse and work mix prevent a causal claim that lane redistribution
improves energy or service performance. More cache reuse skips prefill
compute; a lower MFU alone does not measure practical efficiency. The uniform
control remains the best independently audited unprofiled MFU screen. No
repeat until pass or promotion follows this result.

Actual contained-call prompts range893–29,753 tokens under the unchanged
32,768 combined ceiling. This is neither uniformly full32K work nor sustained
600-second qualification. Neither measured minute reaches50%. Final frozen
benchmark quality, ADK task accuracy, equivalent-quality whole-job time and
energy, and the sustained>50% goal remain open.

The original audits are `closed_audit_v622.json`, `per_gpu_work_v622.json`
and `APC_audit_v624.json`. All1,710 completed/partial attempts and3,420 episode
snapshots are retained. `complete_evidence_file_manifest_v632.json` verifies
37,222 ordered payloads totaling1,642,908,743 bytes by SHA256 and length.
Original failures, CLI/model-call records, patches, actor stderr, source
snapshots and CPU terminal evidence remain intact. Raw runtime/cache and
telemetry artifacts remain on Alex.
