# Checkpoint input retention: CPU witness and conditional training bounds

## Observed

[Collector](../adapters/qat_checkpoint_storage_cpu_v1.py), [raw record](../experiments/QATCHECKPOINTSTORAGECPU1.json), and [source-bound assessment](qat_checkpoint_storage_cpu_v1.json).

The command below exited 0 at 2026-09-30 21:40:55 UTC. All four cases passed; no failed attempt was recorded.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_checkpoint_storage_cpu_v1.py --write
```

The actual opt-in chunked factory constructed a synthetic 60-layer Gemma policy, with BF16 frozen base tensors and FP32 rank-32/alpha-64 q/v LoRA. It used the installed nonreentrant layer checkpoints and actual `qat_full_update.episode_segment_loss`. The actual storage context exited before scaled backward, matching the updater. No real checkpoint tensor values, CUDA initialization, FSDP or optimizer were used. A CPU math primitive substituted for the efficient CUDA attention primitive; no CUDA dispatch claim follows.

| Synthetic length | Storage mode | Distinct layer-input storages alive before backward | Retained bytes | Saved-tensor unpacks | Layer calls including recompute |
| --- | --- | ---: | ---: | ---: | ---: |
| 65 | default `gpu` context, tensors on CPU | 60 | 124800 | 73 | 120 |
| 65 | actual `save_on_cpu` context | 60 | 124800 | 73 | 120 |
| 129 | default `gpu` context, tensors on CPU | 60 | 247680 | 73 | 120 |
| 129 | actual `save_on_cpu` context | 60 | 247680 | 73 | 120 |

Each saved layer input had shape `[1, length, 16]` and BF16 dtype. Observational hooks used weak references and deduplicated storage identities, rather than retaining their own copies. Both modes completed finite, nonzero adapter backward with no frozen-base gradients. Loss values matched between the two modes at each length; adapter-gradient equality was not measured. On CPU, PyTorch's real offload pack hook returns the same CPU storage, so this demonstrates hook reachability and retention, without measuring a CUDA-to-host copy or GPU memory release.

The companion assessment pins 38 files. Inspection found that `inspect.getfile` on the decorated checkpoint function identifies `torch/_compile.py`; the assessment additionally pins actual `torch/utils/checkpoint.py` and installed HF checkpoint-layer/configuration sources. The observation was not rerun or rewritten.

## Conditional bounds

Assume the current parameter-only six-rank FSDP keeps 60 distinct, full-sequence BF16 layer inputs resident per rank, as witnessed in the installed checkpoint implementation. For real hidden width 5376, their bytes are `60 × length × 5376 × 2`. Add the separately pinned optimistic resident BF16 base estimate, approximately 11.718 GiB per rank. This omits other saved tensors, adapters, optimizer, gathers, outputs, workspaces and recompute peaks.

| Sequence length | Layer inputs per rank, GiB | Inputs plus optimistic resident base, GiB | Selected 4090 budget with 2 GiB reserve |
| --- | ---: | ---: | ---: |
| 32768 | 19.6875 | 31.4055 | 21.9883 |
| 65536 | 39.3750 | 51.0930 | 21.9883 |

Under these assumptions the unchanged default GPU-storage training path cannot fit the selected 4090s even at 32768. Forward projection/MLP/RoPE chunks reduce transient allocations but retain these checkpoint inputs. This is a source-supported conditional exclusion, not an observed CUDA OOM or proof that another training schedule is impossible. The earlier no-autograd forward estimates retain their original, narrower scope.

CPU offload changes the GPU-residency assumption. If all six ranks simultaneously retain the stated maximum length, saved inputs alone require 118.125 GiB at 32768 or 236.25 GiB at 65536. With the planned 40 GiB host reserve, these become 158.125/276.25 GiB against the observed 246.9515 GiB physical RAM. The 32768 figure leaves an unqualified candidate; the simultaneous 65536 configuration exceeds that reserve envelope. This does not establish that all six ranks must run maximum-length segments simultaneously, and excludes other host allocations.

## Next qualification

The next training candidate must select CPU activation storage explicitly and measure real D2H traffic, GPU/host peaks and backward/collective behavior. Independent exact-byte review and the actual tiled CUDA prerequisite precede model admission. Preserve raw natural-action parity criteria, rank32 and K=6. Real update/export/synchronization/checkpoint-resume/held-out evaluation, controlled inference, and 32768-input plus 32768-output serving remain required. A changed checkpoint/offload/distribution schedule needs separate qualification before the simultaneous six-rank 65536 case.
