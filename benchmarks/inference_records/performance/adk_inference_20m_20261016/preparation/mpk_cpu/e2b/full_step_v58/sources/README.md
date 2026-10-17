# Actual full E2B ONEPASS integration diagnostic

V58 preserves V57's all-nine native reproduction and original state evidence.
V57 stopped before Mirage because suppression=None was converted with tuple().
The native model treats None as no suppression; V58 preserves that empty-mask
behavior and adds its regression. It also saves the native cap2 request/reply
before taking logits, retaining the reply if a subsequent adapter phase fails.

V56 stopped before Mirage because three B6 replies differed; all three serial
replies,621 loaded tensors and six captured BF16 boundaries matched V45 exactly.
This preserves the original nine input/warming calls, private capture pool,
334/445 useful snapshot and extra335/446 observation. All three serial replies
and621 actual loaded tensor bytes must match. B6 output variation is recorded
as diagnostic evidence; it cannot qualify model quality or speed. The repository
contract distinguishes floating-point repeatability from numerical accuracy.
This is a declared diagnostic-protocol correction, not a claim that V56 passed.
The extension adds
V55's host-prepared native cache export and a bounded two-call observation of
the native language-model head after the original control is complete.

A fresh native cap2 call must reproduce the target's first two tokens and retain
finite BF16 logits before multimodal suppression. Then native cap1 prefill must
reproduce the first token. The export binds live original weights and all15
owner caches, verifies copied K/V bytes against actual physical native pages,
and supplies the live model's original suppressed token IDs. No weight reload,
synthetic model state, reference fix or verifier internals enter inference.

The full909-node/20,167-task/845-event graph uses verified mode10 in all35 MLP
layers and the sealed runtime33. V54 independently closes its precise compiler
flags and SM89/120 launch resources. This diagnostic uses GPU1,64 workers and
four local schedulers. It saves the first real model logits and raw task trace;
sampling applies the original suppression mask followed by greedy argmax.
The host token loop stops at the first native-prefix mismatch, natural EOS/cap,
or a greater-than4x slowdown after eight steps excluding the first trace export.

Bounds: nine original controls, two native diagnostic tokens, one native prefill
token and at most511 actual model steps. Docker8CPU/32GiB/450s, parent480s,
queue10CPU/40GiB/540s. GPU6 is excluded. Every run preserves partial/failing
outputs. No automatic GPU successor or model-quality/speed promotion follows.
First-step differences from native BF16 are diagnostics computed in FP64, not
an independent ideal-FP64 whole-model reference. Full functional quality,
resident device token progression, serving integration and matched600-second
metrics remain required.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v56 -p 'test_*.py' -v
```
