# Q0PREFIX: Gemma 4 shared-prefix score shift

## Observations

- `experiments/Q0PREFIX/rank_0.json` through `rank_5.json` record a completed no-update, six-rank comparison. The 1,332-ID input is exactly the first 1,332 IDs of the 2,048-ID input; `adapters/qat_prefix_invariance.py:23-42,85-100` validates pinned source hashes and IDs before loading. Each rank scores target positions 1–1,331 after sequential `eval()`/`no_grad()` forwards through the same loaded policy (`:101-125`). The score helper uses hidden position `p-1` to predict ID `p` and applies the model's logit softcap before `log_softmax` (`benchmarks/resum_training.py:268-289`). This is learner-only evidence; it does not compare to a server.
- Ranks 0, 1, 5 have *identical* summaries: mean absolute shift 0.10036872 nat, maximum 5.09504128 at target position 944. Ranks 2, 3, 4 have *identical* summaries: mean 0.10919802, maximum 4.54419994 at position 938. Within the first 1,023 target positions, respective means are 0.09977140 and 0.11021776. Thus the effect exists before the 1,024-token sliding boundary. It also differs between GPU-type groups, consistent with earlier cross-architecture evidence in `reports/q0h_arch_diagnosis.md`; the Q0PREFIX artifacts do not identify an exact CUDA kernel.
- The model config has 1,024-token sliding windows and every sixth text layer is full attention (`models/gemma-4-31b-it-qat-w4a16-ct/config.json:270-354`, SHA256 `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2`). The policy sets `use_cache=False`, `_attn_implementation='sdpa'`, and zero-initializes LoRA B on load (`benchmarks/resum_training.py:328-379`; `adapters/qat_train.py:123-190`). No optimizer was involved.

## CPU mask/code inspection

Installed packages: Transformers 5.17.0 and PyTorch 2.13.0+cu130 (`benchmarks/.venv/bin/python -c 'import transformers,torch; print(transformers.__version__,torch.__version__)'`). In `modeling_gemma4.py:1656-1681`, uncached text forwards assign positions `0..L-1` and create separate full and sliding masks. Attention obtains the configured SDPA interface and passes that mask and sliding-window metadata (`:1214-1276`). The SDPA wrapper sends `attn_mask` and `is_causal` into PyTorch (`integrations/sdpa_attention.py:79-169`).

A CPU query using the *installed* mask constructors with the actual text config, `attention_mask=None`, `past_key_values=None`, BF16 dummy embeddings, and lengths 1,332/2,048 found:

```text
config is_causal=True sliding_window=1024 backend=sdpa
create_causal_mask: None at both lengths
create_sliding_window_causal_mask: bool [1,1,L,L] at both lengths
sliding shared 1332x1332 submatrices: exactly equal
2048-mask row 943 allows keys 0..943; row 1023 keys 0..1023
2048-mask row 1024 allows keys 1..1024; row 1331 keys 308..1331
no shared query row allows a key >=1332
```

This follows the mask-skip condition in `masking_utils.py:236-282,373-527,865-1013,1101-1235`: full attention leaves causality to SDPA's `is_causal=True`; sliding attention materializes a bool local causal mask once length exceeds 1,024. The toy reproduces mask construction only, not a loaded model or GPU SDPA execution. An initial CPU attempt failed because `Gemma4TextConfig` has no direct `is_causal` attribute; rerunning with `getattr(config, 'is_causal', True)` succeeded, matching the library's own fallback at `masking_utils.py:909,1145`.

Installed-source SHA256: `modeling_gemma4.py` `299f43aa238020eee25c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7`; `masking_utils.py` `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254`; `integrations/sdpa_attention.py` `53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f`. Lab source hashes: `qat_prefix_invariance.py` `f2633a76026a5bca2e8a91a45044d5ab03f553382d1ef88277bca367ff6d7514`; `qat_train.py` `1dc21907f7b3650f175e1abe66d4a444d9c689f86ef069a127dc6229cfedb31c`; `benchmarks/resum_training.py` `09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7`.

## Ranked hypotheses

1. **Shape-dependent numerical execution, likely amplified through 60 BF16 layers.** The same type of GPU gives exactly identical summaries, while the two GPU types differ. PyTorch SDPA may select optimized CUDA implementations according to shape, mask, and hardware; its local API doc says results can differ by chosen backend and the math backend retains FP32 intermediates for BF16 inputs. Full-attention layers use the `is_causal` fast path, while sliding layers use explicit masks. This fits a shape-dependent reduction/kernel path, but no kernel trace was captured, so the specific operation remains unproven. BF16 GEMMs, RMSNorm reductions, and downstream logit projection can also depend on sequence shape even if SDPA math is fixed.
2. **Future-token leakage in the actual GPU attention execution.** A causal violation could directly explain prefix dependence, including before position 1,024. The installed mask builder does *not* show that violation: its explicit sliding masks are equal on the shared region and exclude future keys, and the full path requests `is_causal=True`. A backend bug or unexpected runtime override is still logically possible, but the present evidence weighs against mask-construction leakage. Q0PREFIX stores only selected-score summaries, so it cannot localize the first divergent layer or kernel.

The observed 4–5 nat worst-token changes are large enough that this is a correctness problem for the current learner scoring path. Do not reinterpret Q0LIVE's failed all-token parity gate or admit an optimizer from these diagnostics.

## One discriminating GPU experiment for the parent to authorize

Run a fresh, bounded **Q0PREFIX math-SDPA arm** with the same pinned IDs, source weights, zero adapter, six PCI-guarded ranks, BF16 dtype, and serial forward order. The only intervention is wrapping both forwards in `with torch.nn.attention.sdpa_kernel(backends=[torch.nn.attention.SDPBackend.MATH]):`. Keep results in a new experiment directory; do not modify or overwrite Q0PREFIX. `adapters/qat_arch_parity.py:88,171` already demonstrates this context-manager pattern. Capture the same per-rank summaries and, if practical within the same run, the first divergent layer's shared-prefix hidden max/mean without storing prompt IDs. The parent must independently admit the GPU lease and pressure cap.

Interpretation: a collapse from ~0.1 nat mean to numerical noise would strongly implicate default SDPA CUDA kernel/precision or dispatch; persistent shifts under math would shift attention to BF16 sequence-shaped projections/reductions or a deeper model-path issue. The explicit-mask CPU result makes a simple future-mask construction error unlikely in either case. Math-only is one factor and preserves the previously failed gate; it is a diagnostic, not training qualification.
