# Small SFT: first local divergence still unknown

The full window pilot fails with a maximum raw-gradient relative L2 difference of 0.71869. Disabling checkpoint early stop leaves 0.71268; this paid ablation did not repair the problem. Each run's six identical reduced gradients represent one reduction result, not six independently located failures.

The retained ledgers show forward layers 0–34, replay 34–0, local/global KV writers 13/14, and all 20 shared readers retaining their map, tensor identities, versions and producer tags during replay on every rank. Values were not compared. A map substitution or early-stop-only repair has little current support. The primal loss difference also requires investigating forward semantics.

The layer 33 operation fixture retains no actual passed mask. Its reconstructed predicate and close FW/VJP agreement do not prove equivalence to the HF runtime mask. Only 47 dQ query rows are active. The worst reduced gradient is layer 1 v_proj.lora_B; that does not locate the first local difference.

The next decision starts with the actual mask and conditional forward. On native rank 2/layer 1, capture Q/K/V/Y, real incoming, effective causal/scale/window/length/stride arguments, mask-producer witnesses and predeclared actual mask rows. HF passes effective is_causal=False when a mask is present; the window primitive's causal flag is a separate contract. Never infer full-mask equivalence from selected rows. Require the pinned construction path and unchanged runtime conditions, or keep that equivalence unknown.

The native sweep also captures small layer 33 Q/K/V/Y anchors matching the existing candidate fixture, with common initial adapter/input identities. Reuse those candidate bytes for a sampled primal comparison; do not rerun its training or arithmetic. No earlier-layer operands, incoming or passed mask were retained, so one native FW/BW sweep is needed for the early probe. Complete original collectives and finite-gradient checks, then stop cleanly before clip/Adam: no warmup update, reset, or repeated full pilot.

After closure, compare window forward with the captured native Y on identical operands and the verified mask contract. Resolve any primal/mask difference first. Only then interpret input VJP. Agreement would still leave the full-model hold and require later paired checkpoint VALUE comparisons. No cache rewrite or tolerance widening is justified yet.

Future capture limits: 100/110/120 seconds worker/controller/queue, original all-six allocation, 26 CPUs/128 GiB host, 512 MiB fixture, at most 1 MiB mask rows and 256 KiB primal anchors, 8 GiB disk floor, zero Adam. Future operation: 80/90/100 seconds, GPU 2 compute/all-six exclusive, 8 GiB device/host. Root must review and admit executable code; current vLLM profiling owns the cards.

A qualified local window could remove masked score work in 28 layers. Historical 12.53× operation timing and roughly 15-second failed-pilot timing remain provisional, with no 32K sustained-MFU qualification. The FA4 mask/future-tail repair stays separate. Exact receipts, source pins and limits are in the adjacent JSON.
