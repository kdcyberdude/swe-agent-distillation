# Native attention repeats vary on one warm-batch case

Both numerical GPU jobs complete:109.096s on physicalGPU0/SM120 and94.200s on physicalGPU2/SM89. Independent CPU739reconciles all108one-token responses, frozen prompt/rank bindings, native MTP2runtime/sharing, every reported probability gap and actual APCreuse. All queue sources/logs, inputs, warm controls and raw model/step bytes are retained. Six CPUregressions passed before GPUadmission; the original zero-job syntax-preparation failure remains preserved.

Each engine executes native/M32/native phases on one label-blind divergence context and two identical-output controls from its original replica. All54responses per engine complete. Requesting log probabilities preserves the selected token in all nine serial controls per architecture. The M32phase selects77calls per engine; native phases select0. Actual cold/warm prefix caching passes throughout.

On5090, GSM8K996changes token in the M32warm-batch observation **and in the later native phase**. The before gap is0.125; M32and native-after both tie at0.0. Native repeats therefore fail this narrow token control. The M32-to-before probability differences on all three warm-batch cases also occur in native-after. This result cannot isolate an M32cause.

On4090, all selected native tokens repeat and M32changes no selected token. Serial reported probabilities match exactly across phases. Batch3probabilities change with M32 by up to0.237341on shared top-token entries while native-before/after repeat. The selected GSM8K482context has a0.0top-two gap in all four cold/warm/serial/batch observations. These sampler probabilities are not raw logits or FP64references.

The native output-head source already shows BF16projection output and BF16softcapping by default, plus a native FP32-output route on unchanged BF16operands. Ties and discrete gaps motivate actual hidden-state/head-weight capture and all-vocabulary FP64comparison; they do not prove a head cause or a quality improvement. The next protocol is[predeclared](../head_precision_actual_inputs_v740/prospective_protocol_v740.json), with no model/GPUadmission yet.

Recomputing a shared context as prefill differs from replaying original cached decode, and these eager B1/B3observations do not reproduce production B128/graphs or useful full32Koccupancy. Original MTP2quality remains1077GSM8K/119HumanEval/18retrieval against1088/115/18; GSM8Kfails. Original benchmark caps and reference stay fixed. No whole-model causal attribution, quality, end-to-end speed/energy or >50%MFUpromotion follows.
