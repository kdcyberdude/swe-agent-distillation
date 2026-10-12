# Six-recipe readiness and native capture routing

Prepared 12 October 2026. CPU-only audit and preparation; no admission, enqueue,
GPU, lease, service, model-payload or `/alex` output action was taken. Root owns
all dispatch. New source/proof preparation used CPU42 with one CPU and no CUDA.

## Immediate ready experiment

The highest-value native E2B SFT diagnostic is
`baseline32k-small-SFT-native-early-capture-v4`: one unchanged original 32K
forward/backward sweep on all six ranks, stopping at the joined preclip frontier.
It captures actual layer1 Q/K/V/Y/incoming and passed mask rows, plus sampled
layer33 primal anchors. There is no reset, clip or Adam. It tests whether the
window candidate's failed full-model pilot begins with a forward/mask mismatch;
layer1 is an early probe, not an established first divergence.

V3 was independently source-reviewed but cannot currently pass its root-disk
guard: root reported 7.6GiB free versus the unchanged 8GiB+544MiB requirement.
V4 keeps that requirement and moves the entire fresh queue/job/worker directory
onto the existing `/alex/gemma-swe-training-perf` filesystem. All old inputs,
controls, source versions and failed receipts remain in place.

The actual v4 CPU proof passes 47 checks in 0.027s, with zero framework imports,
CUDA/GPU calls, authority calls or tensor-payload reads. The prepared packet pins
168 sources. Numerical, training-quality, performance and MFU qualification stay
false/unknown; actual NVMe queued dispatch remains unverified.

The authoritative new files are `baseline32k-small-sft-native-early-capture-`
`binding-v4.py`, `worker-v4.py`, `controller-v4.py`, `root-v4.py`,
`PREP-build-v4.py`, `CPUproof-v4.py`, `CPUproof-v4.json` and `PREP-v4.json`, all in
`/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research`.

## Exact root commands

Independent proof (prints a fresh read-only result; avoids overwriting the
retained exclusive proof file):

```sh
taskset -c 46 env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/baseline32k-small-sft-native-early-capture-CPUproof-v4.py --check
```

After independent review and fresh owner/lease checks, admission:

```sh
taskset -c 46 env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/baseline32k-small-sft-native-early-capture-root-v4.py --admit
```

Admission creates the fresh v4 AP/review/manifest. The exact existing queue CLI
routes all new job sources, launch/log/receipt files and worker payloads to NVMe:

```sh
taskset -c 46 env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/gpu_queue.py --queue /alex/gemma-swe-training-perf/native-early-capture-v4-queue enqueue /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/baseline32k-small-sft-native-early-capture-manifest-v4.json
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/gpu_queue.py --queue /alex/gemma-swe-training-perf/native-early-capture-v4-queue run --once --slots 1 --cpu 26 --ram 128 --debounce 0
```

Root assigns the dispatcher's actual 26-CPU affinity before the final command;
do not inherit the one-core review affinity. Both queues' readiness/ownership
must be checked. The alternate queue uses the same canonical lab and UUID locks.
Its status and receipt live under the explicit `/alex` queue, so consumers using
only the default queue will need a retained pointer/readout after closure.

Expected terminal receipt:
`/alex/gemma-swe-training-perf/native-early-capture-v4-queue/jobs/baseline32k-small-SFT-native-early-capture-v4/receipt.json`.
Expected operands/masks/anchors:
`.../worker/native-early/{operands,mask-rows,anchors}.safetensors` and `metadata.json`.
All six `rankN.json` files must report joined preclip frontier, finite gradients,
clean cleanup/restoration and no capture errors before the fixture is reusable.

## Guards and source binding

- Frozen root-v3 lines57–58 contain the original `disk_usage(ROOT)` and
  `free >= owned_output_max_bytes + disk_headroom_bytes` guard. New root-v4
  reversibly replaces only its filesystem argument with the pinned existing
  NVMe output filesystem, retaining the exact threshold. It requires a direct
  existing `/alex` base and a same-filesystem nonsymlink queue if already present.
- The inherited controller-profile-v6 lines31–37 create the supplied output and
  send it unchanged to torchrun. New controller-v4 substitutes a check that the
  output resolves exactly to the pinned queue/jobs/v4-label/worker path before
  mkdir. All original environment, timeout, RSS, payload-cap and cleanup guards
  stay in the inherited controller body.
- `grpo-fullcycle-root-default-20261011-full60-worker-v7.py` lines120–138 reads
  `output.parent/job.json` and `launch.json`. It validates exact controller/rank
  argv, AP digest, source closure, boot, all-six UUIDs and live inherited lease
  ancestry. It imposes no fixed default-queue directory; this relationship remains
  valid when the complete job directory is on NVMe. Fresh worker-v4 clones the
  actual shared function globals for ENTRY4/PREP4/AP4, including nested source
  functions, just as v3 did.
- `gpu_queue.py` lines339–360 expand `{output}` from the selected queue and write
  the complete launch/source witness there; line371 already supports `--queue`.
  No queue implementation change was made.
- One pre-existing queue source change requires an explicit rebind: v3 pins
  `f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06`, while current
  source is `1221125e0ed6aa115c6559247b57cd067789fe3325f33dd1ba642d052263c33b`.
  CPUproof-v4 verifies the complete bidirectional source inverse: the only delta
  raises the general queue timeout ceiling3600 to7200 seconds. Capture remains
  120 seconds. The old source archive is pinned at
  `benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_quality_pointer_v1_r6/sources/f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06`.
  V4 records both identities and replaces that single source pin in both PREP
  and the inherited root additional-source closure. Every other v3 pin stays
  unchanged. The initial v4 builder correctly rejected this stale pin before
  any packet/admission/runtime was produced; the corrected builder passed.

Unchanged bounds: worker/controller/queue100/110/120s; GPUs0–5 exclusively;
26 CPU threads;128GiB host RSS; device allocations30GiB on0/1/5 and23GiB on2/3/4;
512MiB fixture,1MiB mask rows,256KiB anchors,544MiB owned-output guard;8GiB headroom.
Allocator ingress remains `environment={"PYTORCH_ALLOC_CONF":"expandable_segments:True"}`.

## Six native recipes and ranked next work

| Priority/recipe | Current evidence | Next decision and readiness |
| --- | --- | --- |
| 1. Small SFT | Actual shared600s MFU bounds6.309–6.529%;17 genuine updates in the distinct607.237s baseline. All-six/ten-minute byte coverage exists, numerical/training quality held. Window pilot≈15s/update fails full raw-gradient/state gates; disabling checkpoint early-stop still fails. Retained layer33 operation agreement alone does not prove actual passed-mask equivalence. | V4 early native capture above is ready for root review/admission. After closure, check actual mask/primal on identical represented inputs before conditional VJP. Do not repeat early-stop, layer33 split or failed600s candidate runs. |
| 2. Large SFT | Shared600s bounds12.131–12.249%; some minute upper bounds below10%. Fused32K dK/dV operation20.649→5.189ms passes native-relative screen; actual pilot226.149→215.563s/update is provisional and fails state/moment checks. | Reuse retained raw/state/operation evidence to qualify significant gradient errors and locate first difference before another pilot or600s run. No freshly prepared qualified sustained candidate is ready. Moment signs nearzero alone do not prove incorrect training. `baseline32k-large-SFT-fusedKV-pilot-actual-readout-v1.json` and `...firstmoment-diagnostic-v1.json` retain the paid controls; do not rerun them merely to reproduce known failures. |
| 3. Large vLLM | No complete600s prefill+decode baseline. Head-gap-v3:32 sampled M2 batches; forward12.917ms median,head1.673ms,sampler0.318ms,adjacent gaps35.402ms. Durable receipt wall union≈31.132ms/batch versus four raw D2H calls≈0.310ms.492 actual output tokens and1476 receipt joins pass. | Prepare a focused write/flush/fsync attribution and group-durability protocol preserving all three receipt categories/action and durable acknowledgments. Existing witness-batch prototype is not composed with head3 timers, and copy batching does not address the dominant measured observer wall. No new ready writer candidate/600s baseline packet was found. |
| 4. Small vLLM | No independent600s full inference result. Native E2B M2 actor components/rollout receipts are retained. | Bind actual scheduler query/cache rows to useful prefill/decode/head FLOPs, explicit physical allocation, sampling and natural context occupancy before a sustained runner. Native actor component timings cannot substitute for the missing recipe. |
| 5. Small GRPO | Native TRAIN#49 `fastapi_11355` completed899.678s with six zero rewards and no update; actual-q max0.81368 exceeds0.1. Tasks46/47 also earned zero-variance skips. | Diagnose native reward/score correspondence before another full rewardless cycle. Preserve K6, original task order, fresh seeds and genuine-update requirement. No qualifying native complete-cycle600s result. |
| 6. Large GRPO | Original actor/learner score gate rejects; no genuine learner update. Passive layer20/window408..1431 own-input FP32 reference passes, but represented past-KV drift drives≈19.18% output change versus≈1% Q-only. | CPU-localize offending cache keys and first upstream divergence using retained window/stage files before another model run. Preserve every original control/q gate; no prepared numerically qualified native full-cycle candidate is ready. |

Primary receipts: small/large
`baseline32k-{small,large}-SFT600-observer-query600-actual-readout-v{2,1}.json`;
`baseline32k-vllm-head-gap-actual-readout-v3.json`;
`baseline32k-small-grpo-cycle13-actual-readout-v1.json`;
`baseline32k-large-grpo-past-row-window20-{paired,CPU-reference,sensitivity}-readout-v1.json`.

Useful MFU nominal denominator stays1124.1TF/s for all six dense-BF16/FP32-accumulation
boards. Useful FLOPs exclude checkpoint replay, packing, padding and communication;
elapsed workload includes them. DRAM8400GB/s and per-card/direction PCIeGen4x16
31.507692GB/s are nominal references, not proven topology limits. Actual peer
diagnostics support remote-memory correctness and26.26–28.09GB/s synthetic copies
on relevant shard edges; training transfer paths/host staging need actual traces.
No milestone is earned by a whole-run average whose individual minutes fail.
Root is independently repairing the dashboard DRAM aggregation; the audit's
readiness decision does not use that displayed bandwidth percentage.

## Separate Unsloth cohorts

Official default notebooks/datasets (SFT1024/8192 and GRPO4096) remain separate
from native SWE/QAT and requested32K adaptations. The completed default E2B
100-step schedule uses a33+67 interrupted/restored trajectory with audited
positive-LR updates; it does not prove uninterrupted equivalence or convergence.
The notebook uses `FastVisionModel`, `fast_inference=False` and ordinary
`model.generate`; its generation is not the small-vLLM recipe.

Latest103/TF5.8 sharded adapters: E2B-v7 and large-v11 returned actual native-stop
rollouts but both reject CPUint64[1,1] `forward_inputs` before any learner callback.
E2B queue169.232s/generation64.102s; large queue278.975s/generation110.085s are
diagnostic scopes, not comparable performance. E2B PREP-v8 explicitly routes
unused CPU integer padding metadata while preserving computational guards;
root/other agents own that continuation. Functional-to-sustained PREP-v2 is a
proposal requiring real functional success, installed-source/query/stream/cache
binding, counter and observer-overhead gates, then a freshly frozen600s worker.
Neither default nor adapted reference currently supplies native six-recipe MFU
qualification, and no official large31B GRPO notebook was found.
