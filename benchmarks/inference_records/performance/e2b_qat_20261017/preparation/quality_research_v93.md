# Accuracy preservation under batching

The human clarification concerns task accuracy without degradation. Individual
answer changes are diagnostics, not automatic failures. This follow-up keeps
the existing paired-accuracy protocol and all original run receipts intact.

## What the research supports

- Match checkpoints, prompts, tokenization, sampling parameters, output caps,
  grading, context/compaction policy and GPU routing. Measure task correctness;
  identical text is a separate repeatability property. The
  [lm-eval methodology paper](https://arxiv.org/html/2405.14782v2) distinguishes
  uncertainty from sampling benchmark items from other forms of variability.
- Compare the same items with paired accuracy intervals, separately by benchmark
  as well as in aggregate. The
  [ACL statistical-testing guide](https://aclanthology.org/P18-1128/)
  discusses choosing tests that respect paired observations and the metric.
  McNemar tests a difference; a large p value does not establish equivalence.
- Use a fixed, prospectively bounded set of matched A/A and A/B repeats for a
  final proposed configuration. A/A measures serving repeatability; A/B measures
  the optimization's effect. Keep repeated outcomes clustered by unique item,
  report every run, and do not retry until a favorable result appears. This is
  our design recommendation, not a universal repeat count supplied by a paper.
- Preserve the workload's actual decoding policy. The existing functional
  reference is greedy with seed42; changing seeds or temperature to manufacture
  sampling variability would change that comparison. Sampled ADK trajectories
  need a separate matched evaluation under their actual sampling parameters.
- Check numerical correctness against represented higher-precision inputs
  before expensive task evaluation. Functional accuracy cannot excuse an
  incorrect attention operation, changed quantization or context truncation.

## What can be concluded

V10 and V16 score1221/1501 and1223/1501. The paired observed change is+0.133
percentage points; its approximate95% interval is[-0.897,+1.165]. This does not
establish either degradation or zero-loss non-inferiority. Math, code and
retrieval retain separate simultaneous intervals. These functional proxies
do not establish official ADK task accuracy.

[Equivalence/non-inferiority methodology](https://lakens.github.io/statistical_inferences/09-equivalencetest.html)
requires an acceptable loss bound chosen before evaluating a candidate.
Research provides no universal acceptable bound for this competition. A finite
experiment cannot prove that two population accuracies are exactly equal.
The current bound remains zero; no positive loss allowance has been adopted.
When evidence is insufficient, report inconclusive instead of passing on the
basis of a nonsignificant difference or failing because answers swapped.

## Installed backend inspection

The vLLM0.30 [batch-invariance documentation](https://docs.vllm.ai/en/v0.30.0/features/batch_invariance/)
lists NVIDIA compute capability8.0+ and warns of a performance cost. Gemma4 QAT
is absent from its explicitly tested model list. This does not prove that the
model is incompatible.

A CPU-only, network-disabled, GPU-hidden read of image
`sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399`
finds an explicit batch-invariant dispatch in unquantized `linear.py`, while
`compressed_tensors_wNa16.py:236` delegates to its selected quantized kernel.
That scheme and `marlin_utils.py` contain no batch-invariance flag reference.
This inspection alone proves neither invariance nor its absence for Marlin;
enabling the environment flag cannot be treated as a validated Gemma4 QAT fix.
No flag, kernel or live source was changed and no GPU job was admitted here.

Inspected source SHA256s:

- `model_executor/layers/linear.py`:
  `094fdf956c35bcfcb44b924a4ff60bb1768285963e4e1ae27f3022dd7e1e852d`
- `model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py`:
  `2a96b958000f6340756f9003d9fa5a7f743c71b76558f7e153dcbad4ab077240`
- `model_executor/layers/quantization/utils/marlin_utils.py`:
  `c51456a32fd1455e10a4b7bb83cdaae535a466720d4517230a54c2659ecb8636`
