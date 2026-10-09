The existing native and GPU-residency absolute accuracy gates remain **failed**. Strict native/candidate repeats and paired outputs are exact for the retained SM120 local/global cases; that establishes residency preservation in this cohort, not absolute accuracy or training quality.

For a single allowed key, the exact derivative is dQ=dK=0. Native FP32 backward computes delta from a separately rounded gO·Y reduction, while dP uses another dot-product organization. Their rounded values can differ despite Y=V exactly. The reference uses its computed dP in both terms and cancels to zero. Requiring bit zero is therefore a stringent algorithmic diagnostic, rather than a universal FP32 accuracy criterion. Different reduction orders can produce different compliant rounded results, as explained by [NVIDIA’s floating-point documentation](https://docs.nvidia.com/cuda/floating-point/index.html).

| Retained case | q0/singleton gQ max | Singleton gK max | Separate FP32 dP−delta max |
|---|---:|---:|---:|
| Local | 8.78e-11 | 5.35e-10 | 5.82e-11 |
| Global | 1.20e-10 | 4.33e-10 | 1.16e-10 |

These scalars support a rounding/cancellation mechanism. They do not measure native internal dP/P/LSE or certify that the residual is acceptable. A future absolute zero budget must come from input conditioning: for D=256, A=sum|gO·V| and a verified FP32 accumulation model can bound the difference of two reductions by a conservative 2γ512·A, before probability, final gradient and cast error terms. A and those terms are unknown here. There is no universal positive residual floor, and no tolerance is proposed from the observed maxima.

The remaining outliers also stay unresolved. Strict local gQ has19 zero-row failures; global gQ has24 zero-row failures plus5 failures in nonzero reference rows. Both Y cases have2 coordinate failures. Whole-component relative L2 near0.16–0.17% does not clear coordinate or row gates. Full gK is not expected zero; other queries contribute. V3’s earlier zero-ULP implementation defect was already fixed and does not explain away these failures.

The smallest conditional next accuracy check is a separately admitted, tiny CPU-only read of retained q0 rows to obtain conditioning scalars and declare a new policy before assessment, while reusing FP32 references. No such read ran. A native-ownership GPU-residency training diagnostic additionally needs SM89 and original-default primitive-preservation evidence; strict SM120 equality alone cannot approve mixed-six training. Keep the current raw/native tail-gradient investigation first. No old receipt changes, GPU dispatch, new contractions, quality pass, performance promotion or hardware-limit claim follows from this audit.

Source and scalar pins, exact original policy, failure counts and conditional bounds are in the [machine-readable audit](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention8-qualified-fixture-resume-20261010-numerical-policy-audit-v1.json).
