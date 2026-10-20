# Current-load q3 M32 range: operation qualified, model witness pending

Both original GPU attempts exit0 without timeout:69.3301seconds on5090 and
77.0534seconds on4090. Independent CPU closure exits0 in83.9469seconds. All34
new represented-input BF16/FP64 numerical cases per architecture pass, with
finite full outputs and own eager/graph words unchanged. Every saved numerical
metric and10-sample timing median is rederived in a GPU-hidden pinned image.
The exact native kernel and FP32 math remain unchanged; only the q3 host tile
and warp selection use M32/four warps. Inputs retain physically disjoint near
31,485token KV pages; this is an operation diagnostic, not serving occupancy.

| Architecture | New counts passing native/candidate graph ratio >=1.10 in both warm and evicted states | Ratio range over admitted new counts |
| --- | --- | --- |
| sm120 | 95–128 | 1.100756–1.390001 |
| sm89 | 117–125 | 1.109732–1.168342 |

[Independent closure](closed_operations_v502_cache.json) preserves all outcomes.
The4090global all34-count gate is false: only117–125pass. Count128fails there in
both original and current cohorts and remains excluded. The5090count128passes
both cohorts but is close to the fixed threshold. No threshold was changed.
The [pinned shortlist](shortlist_v502_cache.json) also reuses the original4090
count64/80controls; the new test does not repeat or erase those decisions.
Original nine controls and both mixed/zero-query cases are reused unchanged.

[Complete operation retention](complete_operation_retention.json) verifies all74
original generated-output hashes and both47-pin GPU archives. All raw tensors
remain onAlex with original permissions. The51-pin CPU archive contains56files/
707,004bytes. These operation timing ratios are not whole-serving speedups.

The [guarded policy derivation](policy_derivation.json) passes exact source
inverses to the existing q5/local/prefill host paths. All72CPU routing regressions
pass, including architecture/count boundaries, dtype/shape, native/local paths
and disabled controls. Two initial pytest environment-resolution failures remain
in their original logs; the successful run uses the existing pinned8.4.2cache.
No system or project environment was changed.

The [actual composed-worker CPU import/forwarding audit](policy_import_closed.json)
passes57source pins and completes in13.3781seconds. Its retained archive has51
files/1,268,565bytes. Actual installer and policy/toggle paths execute in the
pinned image with CUDA hidden; native proposal/verifier bodies and device
properties use explicit CPU fixtures. Native MTP2/BF16/standard-verifier/source
contracts remain. This is not a GPU or model-output witness.

Next, qualify actual q3 selection at120concurrent diagnostic contexts on both
architectures in one native MTP2 engine per card, with native-before/candidate/
native-after phases. Preserve all five original output/stop controls and add120
512-token greedy batch-holding requests per phase, retaining all375responses and
independent committed-position/cache/useful-work accounting. Any ignore-EOS flag
belongs only to that diagnostic batch, never the serving policy. Before admission,
freeze exact constructor/argv/source checks and the independent failure-retaining
closure. No model job or six-GPU serving screen is admitted by this receipt.

The last clean serving best remains48.659334–48.947909%MFU; the dense-graph and
balanced-concurrency screens do not replace it. Sustained600seconds/all ten
minute lower bounds above50%, uniform useful32K occupancy, no-loss task quality,
and equivalent-quality whole-job time/energy remain unverified. A kernel ratio
and CPU source identity do not establish any of these requirements.
