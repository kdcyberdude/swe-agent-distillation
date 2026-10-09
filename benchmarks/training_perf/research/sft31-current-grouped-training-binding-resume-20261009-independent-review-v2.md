# Independent V2 namespace source review

**Source GO for root bounded V2 admission only. No remaining source namespace defect found.**

V1 failed before initialization or training because the compiled nested `row_only_init` looked up `_install_grouped_policy` in the outer execution scope, while that alias existed only in the inner training namespace. The earlier independent source review missed this distinction. V1 remains a retained pre-init namespace failure with no numerical or performance result.

V2 calls the existing public `install_grouped_policy`, which is available in the actual outer scope through `{**globals()}` and uses the live worker module's active installation callback. The frozen root regression executes the actual original compiled outer run, nested initializer and both namespace constructions: V1 reproduces the NameError; V2 records original setup → grouped installation → original initializer. Its GPU-heavy main is a minimal nested call site and the initializer deliberately stops before FSDP. That scope proves the namespace repair; it does not prove training.

All six V2 handoff pins match. The entire worker inverts to frozen V1 through exactly the three declared version-path/label/call seams; the controller inverts through two version paths. Every protected workload, quality, arithmetic, cache and resource field and all210 inherited source pins remain unchanged. Preparation214 and manifest215 source maps and commands join exactly. No helper, numerical tolerance or strict lifetime gate changed.

Root fresh closure/AP/MF/archive/review admission, live six-card ownership, quiet CPU24/math4/RAM208GiB and bounded resource checks remain required. Actual all-rank framework/FSDP/checkpoint/cache/gradient/Adam/state/isolation and performance qualification remain held after execution. No performance or quality promotion follows from this source review.

No framework, GPU, tensor, model or raw trace payload was read or launched; frozen sources and root proof were unchanged.
