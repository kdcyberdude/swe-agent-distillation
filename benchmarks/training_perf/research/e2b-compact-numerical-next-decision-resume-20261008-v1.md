# Compact backward: next numerical decision — 2026-10-08

Compact is not ready for strict numerical promotion. Its two retained strict dQ failures stay failed. A separate, prospectively declared empirical cancellation policy can support a limited operating-domain decision after one small blind operation confirmation. No additional training is needed to resolve this numerical decision.

The fresh22/20-repository native NLL delta is−0.005301 with upper95=0.002680; the expanded66/43-repository delta is0.002683 with upper95=0.006790, both below the frozen0.01 margin. Original44 stays inconclusive at upper95=0.011548. These are one-seed saved-adapter teacher-forced quality results for separately named populations. They do not clear operation failures or prove convergence.

## What is proved, and what is missing

The original28 numerical gates have26 passes and two native/candidate per-head dQ failures at T8166, head3,row500,feature201. Every original row/GQA gate passes. All1,875,968 assessed native/candidate coordinates pass the conditional FP32-gamma/BF16 envelope, but that is not a hardware error certificate.

cuBLAS32F plus disallowing reduced-precision split reductions constrains compute precision, without exposing the executed dot tree or its primitive rounding. [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t). BF16 MMA permits at least single precision accumulation while leaving accumulation order, rounding and subnormal behavior unspecified. [PTX MMA precision contract](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma). More passing samples cannot fill this documentation gap. The standard deterministic gamma_n expression is conditional on its rounding model; no probabilistic or inferred tree-depth replacement is justified here. [Higham and Mary, 2019](https://epubs.siam.org/doi/10.1137/18M1226312).

At the known coordinate the exact represented-input dot is -6.936605512208871e-09, with501 nonzero products and cancellation condition10020.5. Its correctly rounded BF16 answer is -6.9267116487026215e-09. The true BF16 pointwise floor is 9.89386351e-12, or 0.339951ULP. Native error is1.2631e−10 and candidate error1.5541e−10, or4.340/5.340ULP. Calling native error a floor would be wrong: the best BF16 answer is much closer. A native-error multiplier or a5ULP threshold selected from these observations would be fitted to the failure.

## A defensible new risk criterion

This is a NEW empirical policy, not a retrospective pass for the old predicate. All old results are calibration evidence. Freeze the contract and test plan before assessing unseen high-precision rows.

For every represented-input coordinate use full originalT terms, including zero coefficients: r=sum(a*b), S=sum(abs(a*b)), and Q=direct nearest-even BF16 rounding of r. Avoid FP64→FP32→BF16 double rounding. The floor f=abs(Q−r) is mathematically valid; measured native error is a diagnostic.

For each256-feature head/row define:

- F=RMS(Q−r), the exact BF16 rounding floor.
- D=RMS(actual−Q), the deviation from that ideal BF16 output.
- B=0.0045*RMS(r)+1e−6*the original assessed global RMS, the unchanged row budget.

Require **F+D≤B** for native and candidate on every dQ row, alongside every original row gate. By the triangle inequality this is a sufficient row error bound regardless of the vendor reduction order. If F>B, the represented precision cannot meet the budget; admission stops. This allocates the existing budget without increasing it or choosing a native-relative multiplier.

Keep the original point gate on ordinary coordinates. A separate severe-cancellation class is computed from inputs alone: H=gamma_fullT(2^−24)*S and severe means S>0 and H≥abs(r). Threshold1 means this conditional model has no remaining relative-error information. H is a classifier/consistency diagnostic, **not** a proved Tensor Core bound. It uses no observed candidate/native error or coordinate exception list.

For severe coordinates require abs(actual−r)≤B for both arms, plus F+D≤B and the original row/GQA gates. This is an explicit new absolute risk cap at the existing row-budget scale. It prevents a single coordinate from consuming the16*B error allowed by an RMSE-only constraint. Conditional envelope violations remain a veto, without interpreting passes as a proof. The known outlier is severe and meets this new point cap, but that observation is calibration only; the floor-row decomposition has not yet been assessed.

All original dK/dV per-head strict and own/common-reference GQA gates stay unchanged. This policy never excuses a row, GQA, finite, layout, causal-band or represented-input failure. Keep strict dQ false even if the new operating-domain policy passes. Report all failures and original predicates separately.

## Minimum next evidence

1. Freeze/pin the new contract before any new error assessment. Then perform one bounded CPU readout of the existing proofs:880 dQ head/rows and450,560 native/candidate dQ coordinates. Compute direct rounding floors, F/D/B gaps, input-only severe classification and cap distributions. Reuse stored FP64 references and retained successful dK/dV/GQA evidence; do not repeat those contractions.
2. Reuse the independent allT math.fsum proof of the known outlier/feature row. Audit newly discovered reference-midpoint uncertainty with exact BF16 dyadic sums. A rigorous tiny FP64 uncertainty interval is necessary when claiming a rounding floor from an approximate reference.
3. Run one isolated **dQ-only** operation confirmation on the frozen native/candidate implementations and same two retained input cases. Select16 previously unassessed rows per case by a pinned SHA256(inputSHA,T,row,literal seed `e2b-compact-dQ-blind-v1`) order, excluding all old FP64 sampled rows. Test all8 heads/all256 features:65,536 blind coordinates per arm. Keep row500 as an additional labeled regression, not blind evidence. No outcome-based row selection or exclusions.
4. For those few rows use explicit scalar FP64 RN FMA over all originalT terms, or certified exact sums, with source/compiler/mode receipts. Bound its reference error only after proving its arithmetic/ranges; resolve BF16 midpoint intervals with exact sums. A separate32F-output cuBLAS call can choose a different algorithm and cannot expose the accumulator used by the old BF16-output call. [CUDA dot-product arithmetic](https://docs.nvidia.com/cuda/floating-point/index.html).

The operation job is bounded to one leased SM89 GPU2,12GiB GPU,8GiB host, two CPU threads and180s. No model, optimizer, full FP64 attention matrix, heldout scoring or new training. Existing compact-dS byte equivalence and other passed operation references remain valid while source/input pins remain unchanged. First build the CPU readout; a failing floor/row/ordinary-point cap rejects the policy before spending GPU time.

Require zero new predicate violations on every old assessed dQ coordinate and every pinned blind coordinate. Report finite/semantic coverage, original strict flags, all exceptions, errors/ULPs, floor and deviation distributions, row-budget gaps, exactzero/nonzero-S cases and conditional-envelope diagnostics. Native conditioning is descriptive, never an error-floor theorem. Reference global RMS denominators are frozen from old proofs before blind results, so adding rows cannot inflate them.

Passing supports only `EMPIRICALLY_QUALIFIED_UNDER_DECLARED_CANCELLATION_POLICY` for the admitted operating domain. It does not support `STRICT_DQ_QUALIFIED`, a universal roundoff guarantee or automatic best promotion. Root can then weigh that numerical evidence with the already-supported separately named NLL populations and measured complete-training cost.

If original strictpoint compliance is mandatory, the current candidate stays inadmissible. A revised known-RN/compensated/pedantic reduction is a new implementation requiring original operation gates and a complete-cost screen; another training run cannot clear the arithmetic failure.

This source-only decision artifact invokes no GPU or framework and reads no tensor payload. Companion JSON pins every reused report/source and records assumptions, metrics, stop conditions and the unlaunched prospective test.
