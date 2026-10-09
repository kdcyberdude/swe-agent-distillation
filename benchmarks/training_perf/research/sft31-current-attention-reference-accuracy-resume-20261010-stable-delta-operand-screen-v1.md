The CPU operand screen completed C0 in0.021593seconds onCPU44, one thread,24.8MiB actual VmHWM under256MiB AS/15seconds. It read528985bytes of pinned source/small JSON, no tensor payload, framework or GPU. Thirteen analytic checks cover normal/subnormal boundaries, ties-to-even, signed zeros, cancellation, overflow, nonfinite and unrepresented-scalar rejection. All actual512-value operand bytes/digests and retained Decimalu joins pass.

The emulation rounds every product and add to IEEE binary32 RN-even using exact integer arithmetic. Fixed sequential/pairwise/Neumaier trees are CPU experiments; they do not identify the native GPU reduction tree, FMA or temporary layout.

| Retained row | Observed expression absoluteu error | Sequential | Pairwise | FP32Neumaier |
|---|---:|---:|---:|---:|
|[0,1,989]|1.951e-11|9.691e-11|9.691e-11|1.951e-11|
|[0,21,1298]|2.623e-11|4.653e-11|1.895e-11|1.168e-11|

Neumaier equals the observed expression scalar for row1 and reduces row21 scalar error to44.5% of its observed value. Rounded-product errors are−1.843e-12 and+7.354e-12 respectively; output/operand-dot errors versus trueu are+4.469e-11 and+2.834e-12. Compensation of addition alone does not remove product or output/operand error. Sequential/pairwise are worse for row1; sequential is worse for row21.

A compensated-only native GPU replacement is not justified as an accuracy repair: it provides no evidence that the existing significant gQ failures are resolved, and scalaru changes do not prove a gQ improvement. Both retained native gQ errors remain .033294/.131769 against the unchanged .01 predicate. Native temporary/reduction causation remains unobserved. The next source-level contender is the separate centered-softmax-VJP invariant ablation on matching fixed logits/P/dP; original6 and terminal pilot remain critical path. No accuracy, pilot, speed or hardware-limit qualification changes, and the qualified dashboard line remains unchanged.

[Machine-readable result](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-reference-accuracy-resume-20261010-stable-delta-operand-screen-result-v1.json) and [actual CPU receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-reference-accuracy-resume-20261010-stable-delta-operand-screen-receipt-v1.json) retain exact values, source pins, logical reads and clocks. Inherited rusage maxRSS is labelled diagnostic; actual process VmHWM is24,772,608bytes.
