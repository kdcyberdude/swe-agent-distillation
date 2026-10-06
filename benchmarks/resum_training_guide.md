# ReSum segmented-GRPO training gate

**Current route (28 September 2026):** six-rank 32k backward failed on the
RTX 4090 ranks. A separate rank-32, alpha-64, first-60-layer CPU-offloaded
route on physical RTX 5090 GPUs `0,1,5` passed a synthetic 32,768-token
optimizer step, adapter export, and exact reload. Its synthetic adapter also
loaded in BF16 vLLM at an actual 32k limit. These checks do not establish
real GRPO learning. The guarded three-rank `train-step` is prepared while
16 genuine BF16 base-policy rollouts are being collected on those 5090s;
the 4090s run the QAT inference comparison concurrently. The source-frozen
collection must finish before the trainer is changed again.

The training code is in `resum_training.py`. The six-GPU command is frozen in
`resum_training_probe.json`; the GPU probe has **not** passed until its output
contains both 8,192- and 32,768-token forward/backward records on all six
ranks, finite nonzero LoRA gradients, and an adapter export/reload record.
The probe uses synthetic tokens and a same-policy surrogate gradient only to
measure infrastructure. It is not evidence of RL learning or task quality.
The default probe keeps both sequence gates explicit (`--probe-lengths
8192,32768`). An 8k-only adapter export check can be run deliberately with
`--probe-lengths 8192 --output <new-adapter-directory>`; it exercises save and
reload even while the 32k attention path remains under investigation. Its
result must be labeled 8k-only.

The BF16 text-only Gemma 4 31B checkpoint is loaded from local safetensors,
parameter by parameter, into FSDP2 shards. Its tied embedding/head stays
replicated and frozen. The trainable q/v LoRA matrices are FP32, rank 32,
alpha 64, as requested on 28 September 2026. This preserves alpha/rank = 2.
Earlier 8k GPU measurements used rank 16 and do not validate rank 32.
Decoder gradient checkpointing is enabled. The vocab projection
uses 128-token activation-checkpointed chunks; the full
`[32768, 262144]` logits are never kept. Both 8k and 32k probes offload saved
activations to pinned CPU memory after the first 8k backward hit the 24 GiB
cards' memory limit. A later 8k forward/backward passed on all six cards,
but the 32k forward exhausted the 24 GiB cards under SDPA's dense sliding
mask. The queued probe explicitly selects FlexAttention, whose Transformers
mask path uses sparse block masks. Before loading the 31B model, each GPU
compares BF16 FlexAttention with SDPA on 1,056 tokens using actual checkpoint
embeddings, final norm, sliding layer 0, and full layer 5. The context crosses
the 1,024-token sliding-window boundary and retains the real 256/512 attention
head dimensions. The comparison uses the same token IDs and fixed random output
cotangent for both backends, then checks final and per-layer outputs plus both
layers' q-projection gradients. Float64 relative L2 error must be at most 5%
and cosine similarity at least 0.995, with nonzero finite norms. Maximum absolute
error is recorded for diagnosis but is not a gate because it changes with the
checkpoint tensor scale; the earlier randomly initialized tiny model had
unrepresentative attention logits. Flex forward tiles are 32 by 32 and backward
tiles are 16 by 16 with one pipeline stage to fit the 4090 Triton shared-memory
limit. A patched-trainer one-GPU 4090 parity run passed before the six-GPU rerun;
that result checks attention numerics, not 32k training memory. GPU peak,
CUDA-synchronized forward/backward time, sequence length, selected loss-token
count, and adapter checksum are reported per rank.

## Exact training records

Run `prepare` on 16 independent completed run directories (four selected
tasks, four rollouts per task). Each needs `result.json` with a held-out grader
result, `context_requests.jsonl`, and `training_calls.jsonl` with exact
`prompt_token_ids`, `choices[0].token_ids` (or LiteLLM's
`provider_specific_fields.token_ids`), and every generated-token logprob.
The converter checks prompt IDs against the actual request and checks every
logprob's token ID. It will reject QAT capture because its rollout logprobs
cannot be used as the old-policy distribution for BF16 training. Training
collection must request `--temperature 1 --top-p 1` and explicitly disable
top-k sampling. Gemma's bundled generation config sets `top_k=64`, which vLLM
inherits when the request omits it. Local vLLM returns raw model logprobs
before top-k filtering, so the frozen September 28 base and #129 collections
do not contain exact behavior-policy logprobs for a GRPO ratio. They remain
diagnostic evidence; a new collection must verify effective sampling defaults
and forwarded requests before training.

```sh
uv run --no-project --python benchmarks/.venv/bin/python benchmarks/resum_training.py \
  prepare --policy-version base --output /tmp/resum-update-1.json \
  RUN_DIR_1 RUN_DIR_2 ... RUN_DIR_16
```

`inspect` validates the resulting JSON and prints task-group, rollout,
segment, and action-token counts. All eight smoke tasks come from the frozen
`resum_task_splits.json` `training_smoke` selection; the first update uses
four tasks and the second uses the other four.

For each task, the four *original independent rollouts* receive one terminal
reward each. Rewards are normalized within that task. Each rollout's advantage
is then broadcast to every compaction segment. A compaction segment can contain
multiple model calls; the converter derives its boundary from chronological
`request_kind=summary` entries. Each call keeps the exact prompt and response
it saw. Only exact policy-generated tokens carry loss; prompt, tool
observation, and frozen summary tokens are conditioning only. The objective
averages generated-token loss within each compaction segment, then averages
those segments. Calls are assigned across six FSDP ranks; zero-loss padded
rounds keep collectives aligned. Zero-variance task groups contribute zero
gradient. The clipped policy ratio uses the exact old logprob recorded during
rollout. Before an update, a bounded audit compares HF raw logprobs with BF16
vLLM captures and refuses material drift (default mean >0.1 or max >0.5 nats).
The update rejects nonfinite/zero gradients and clips global LoRA norm to 1.
This pilot uses the clipped GRPO surrogate with zero reference-KL coefficient;
it is a controlled ReSum-style training experiment, not an exact reproduction
of the paper's unpublished trainer and hyperparameters.

After the source-frozen base collection produces exact, mixed-reward rollouts,
the first real update uses the guarded three-5090 `train-step`:

```sh
RESUM_ENABLE_GPU=1 CUDA_VISIBLE_DEVICES=0,1,5 NCCL_P2P_DISABLE=1 \
  benchmarks/.venv/bin/torchrun --standalone --nproc_per_node=3 \
  benchmarks/resum_training.py train-step \
  --rank 32 --alpha 64 \
  --rollouts benchmarks/results/resum/training_collection/base/prepared_rollouts.json \
  --policy-version base \
  --next-policy-version update-1 \
  --three-5090-rank-train-step --fsdp-cpu-offload-first-layers 60 \
  --chunked-lora-delta --lora-delta-chunk-size 1024 \
  --unpinned-cpu-offload --trim-cache-before-backward \
  --attention-backend flex_attention \
  --output benchmarks/results/resum/training/update-1
```

Stop the training process, serve **that exported adapter over the same BF16
base** with `serve_model.py --max-lora-rank 32`, and collect the second batch
using the updated policy. The serving helper's generic default is 16, so this
explicit flag is required for the rank-32 adapter. Prepare those
rollouts with `--policy-version update-1`, then run `train-step` with
`--resume benchmarks/results/resum/training/update-1`,
`--next-policy-version update-2`, and a new output directory. Resume loads
the saved adapter and three rank-local AdamW optimizer states. A task outcome
claim also requires held-out validation after the second update; a successful
synthetic probe or finite policy loss does not establish quality.

An exported adapter includes `adapter_manifest.json` with a logical tensor
checksum and a SHA-256 checksum of `adapter_model.safetensors`. The collector
checks the file and uses the tensor checksum as `checkpoint_id`; resume checks
both values before loading weights.

Remaining integration gates before relying on a real update: inspect exact
BF16 rollout capture and mixed task rewards; confirm the guarded three-rank
train-step can process real segments and save its optimizer state; serve the
resulting trained adapter over the same BF16 base; and compare held-out tasks
using matched BF16 inference settings. The six-rank 4090 backward failure and
the successful three-rank synthetic/vLLM gates are separate results.
