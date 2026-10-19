# Feasibility of the current quality acceptance rule

This analysis executes the unchanged statistics code on a mathematical
counterfactual, without model inference or regrading. With the original reference
outcomes and a hypothetical candidate correct on all 1,501 examples, the current
verdict is still inconclusive. The retrieval reference is already 18/18.

For that frozen retrieval set, all 19 possible candidate scores leave the lower
simultaneous confidence bound below zero. Even the best case, 18/18, has interval
[-24.1503,+24.1503] percentage points under the original simultaneous rule.
With reference accuracy one, the paired covariance product is zero and the
implemented lower bound is the candidate Wilson lower bound minus one. Its
maximum is `-z²/(n+z²)`, strictly negative for finite sample size in exact arithmetic.

This establishes a limitation of this fixed perfect-reference component and its
acceptance rule. It does not show that every possible future statistical study
is incapable of establishing non-inferiority. New independent evaluation would
need a predeclared design with original inputs, scores and failures preserved.
Neither a large p value nor this counterfactual establishes actual model quality.

The user has been asked what evidence should define “no quality loss.” Until
clarified, the original zero margin, frozen scores and inconclusive verdict
remain unchanged. Performance work continues independently. No easier quality
threshold or acceptance rule is selected by this analysis.

See [counterfactual and all-score check](gate_feasibility.json) and the unchanged
[statistics implementation](../../../../../training_perf/inference_adk_qat_quality_stats.py).
