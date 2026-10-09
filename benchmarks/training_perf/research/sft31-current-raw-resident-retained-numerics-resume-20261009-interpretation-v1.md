The retained structural screen passed all 6,820 tensor-pair comparisons: finite arrays, matching declared coverage/geometry, the expected zero first LoRA-A gradients, nonnegative Adam-v and six Adam steps. This does not promote numerical accuracy, pilot quality or performance.

| Scope | Active-parameter median relative L2 | Maximum relative L2 | Minimum cosine |
|---|---:|---:|---:|
| Update1 reduced LoRA-B gradient | 0.011007 | 0.042784 | 0.999466 |
| Terminal full adapter | 0.059304 | 0.850280 | 0.642139 |
| Terminal Adam first moment | 0.248469 | 2.282349 | -0.622219 |
| Terminal Adam second moment | 0.703329 | 6.245843 | 0.246602 |

These are unweighted per-parameter native-relative diagnostics. The first gradient is exported after FSDP reduction and before clipping; the first unreduced local divergence remains unknown. The terminal adapters and moments reflect six potentially diverging updates. Local and full adapter exports are two views of the same state.

The largest relative-L2 value, 6.245843, belongs to terminal Adam-v for layer12 v_proj LoRA-A. Its native RMS is 1.82e-12 and its maximum absolute difference is 1.85e-09. It is not a first-gradient error or a model-quality rejection. The largest first-gradient relative L2 belongs to layer18 q_proj LoRA-B (0.042784). No tolerance was derived from these outputs.

Native is not a higher-precision reference. Existing common native higher-reference outliers and the unresolved tail remain held. Exact final hashes do not establish an error. The next useful quality decision is the separately prepared common-native held-out evaluation of the saved terminal adapters, with zero new training updates and the original 0.01 nats/token margin and bootstrap policy. Numerical, repeatability, fresh pilot, broader quality and performance promotion remain false.

Read only the frozen small result and existing source review on CPU44; no arrays, traces, framework, GPU work or repeated tests.
