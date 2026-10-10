Prepared matching-control admission helper; actual admission is held.

The helper consumes the frozen 609-source matching-control PREP and two future independent receipts: `independent-source-review-v1.json` for the packet and `independent-root-admission-review-v1.json` for this helper. Both must pass without blockers. The latter must publish the complete PREP map, packet review source map and helper pin. The root review preserves the full published map; AP sources remain exactly PREP sources plus PREP and root-review pins, and MF adds only the AP pin. Helper/review provenance belongs in the root review and cannot add forbidden AP source keys.

The helper admits only the five existing ReadyV4 private switches. Original assignment, original six global batches, ordered UUIDs, rank seed/state/reset/Adam/checkpoint, forward P2P/native input VJP, no cache/profiling, and time/energy boundaries remain protected by the actual composed admission function. Matching-control root binding remains byte-for-byte unchanged. Fit, runtime/finite closure, matching accounting and all qualification remain held.

Its ROOT-only `main()` requires CPU47, empty CUDA visibility, math threads1, 4GiB RAM and120s. Only root may invoke it after independent review and a separately declared actual source-admission cost. It writes the canonical root review/AP/MF/admission receipt and does not enqueue. This preparation did not invoke it on disk.

The proof calls that exact main against RAM-only output/stat overlays, then the full current worker admission and original queue validator. Twenty missing-provider controls cover all ten mandatory providers before and after root-review publication; additional protected assignment/corpus/UUID/metric/switch/registry and blocked-review controls reject before MF. Historical runtime/finite evidence is modeled with exact declared references, and actual independent review remains unearned by this author proof. No model/framework/GPU, job, archive, trace, state or tensor reads and no canonical writes.

Source-only proof command (CPU43):

```sh
taskset -c 43 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 timeout 60s python3 -B benchmarks/training_perf/research/sft31-current-placement-matching-control-resume-20261011-admission-helper-preparation-proof-v1.py
```
