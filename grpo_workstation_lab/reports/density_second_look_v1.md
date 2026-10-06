# Density failure: independent second look

This CPU-only review is complete. The unchanged mean 0.02 / maximum 0.10 probability gates still fail. No admitted source, GPU process, HTTP service, Docker container, or lease was changed. This is an independent subagent review; Bugbot was unavailable.

## Actual evidence

The current literal421 + BF16 attention9 arm produces mean **0.11526886**, maximum **3.64331913** on the historical full P12109/T35 call. Its first genuine postcompaction call has mean **0.00523643**, maximum **0.19427979**.

At historical action7 / token519, current raw target is **8.125**, softcapped target **7.96875**, and FP32 LSE **17.975954**, giving **-10.007204**. The old literal421 / FP32 attention8 /4090 result was **13.3125**, **12.5**, **19.057577**, giving **-6.557577**. Hardware, attention dtype, and packed-cache lifetime differ; a norm regression is not isolated.

Saved hidden rows differ in 5,355 of 5,376 BF16 values, relative L2 **0.44665**, cosine **0.90911**. Current M1 and head128 agree exactly on the worst row, and differ by less than6.2e-6 on other selected rows. Head batch geometry does not explain the giant current discrepancy.

Earlier same-factory18 hardware comparison had a giant late hidden difference. However, an earlier factory19 nativeMarlin / attention8 run on5090 reached **-6.577205**, maximum **0.21332**. Hardware alone is therefore insufficient. Native v1 versus v4 changes CPU packed-cache retention; attention and wrapper/cache behavior must remain visible when interpreting results.

## Next bounded evidence

Root is preparing the same5090 literal421 run with FP32 attention8 on the two original full calls. This isolates the attention switch from the current normpair. Root also plans independent native-current HTTP prefill density for identical saved token arrays. Prefill and decode can have different numerical geometry: keep the strict gates and report the actual result. Further operator diagnosis should capture the first diverging boundary on the exact worst prefix and replay its saved tensor.

## One on-policy update with native values and a learner VJP

A native-valued STE is a scientifically coherent approximate training realization for one optimizer step after a complete fresh K6 group. Its forward density must be actual native current density; its backward Jacobian can be the explicitly disclosed learner VJP. At unchanged policy, the ratio is1, so the first clipped-GRPO gradient is the advantage-weighted score gradient. This does not prove an exact native-kernel derivative or reproduce the paper authors' exact implementation.

Keep original behavior scores immutable. Independently evaluate native-current scores for the identical prompts/actions and current adapter, and retain mean0.02/max0.10 checks over every real action in the complete group. Filling current scores from the old scores and announcing a parity pass is circular. Existing custom learner/native forward parity remains failed; keep that diagnostic separate.

Freeze the adapter through all gradient accumulation; take one actual optimizer step afterward, with true zero-variance skips. Verify finite useful gradients, update/export/adapter synchronization/fresh resume and actual native serving. Export/sync before each later iteration and collect six fresh rollouts. A second update on the same group requires native-current reevaluation after the first update.

No complete group native-density gate, chosen-realization32k backward, six-iteration result, or50percent elapsed-time reduction is established by this review. Freeze a working correct baseline before measuring the optimization target.

The JSON companion binds the actual reports, saved hidden tensors and relevant source hashes.
