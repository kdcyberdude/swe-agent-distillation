# Independent compact graph-operation closure

**PASS for this retained local1627 operation screen.** Queue job `sft31_astra_current_attention_graph_resume_20261011_gpu5_v1` completed with C0exit0 in4.865461s at2026-10-11T03:08:14.928789Z. The retained launch/job/receipt command and source maps join; actual worker reports physicalGPU5's RTX5090 UUID `GPU-1738707b-dfa6-96df-839a-a291d4272011`.

For layers0 and1, all four full components Y/gQ/gK/gV are finite and exact native-versus-graph: **8/8 component comparisons**. The same eight native-versus-retained-capture components are finite and exact. These are producer GPU comparisons whose compact results and source bindings were independently checked; this CPU readout did not reopen tensor payloads or recompute tensor arithmetic.

Two graph keys match retained layer input shapes/strides: forward and VJP, window1024, local sequence1627. The original captured layouts were restored. Ten logical calls per phase equal two fixture cases, one warm timing call and seven timed calls. Independently summing each graph's original per-call ledger delta ten times exactly reproduces all operation, packing, fused and fill ledgers. Two native warmups and one capture per graph are excluded from productive counters. Reported changed-input replay, independent live output clones, graph teardown and validity of returned outputs after teardown all passed their source-bound runtime checks.

| Local complete operation | Native host median | Graph host median | Native/graph |
|---|---:|---:|---:|
| Forward |5.269601ms|2.442026ms|**2.157881×**|
| VJP |14.073715ms|5.793470ms|**2.429238×**|

All seven pairs per phase were checked for finite positive timings; medians and ratios were independently recomputed. The producer alternates native-first/graph-first, with both complete paths warm. Graph timings include input copies and owned output clones. Host completion ends after the CUDA end event synchronizes. CUDA stream medians give2.157830× forward and2.432396× VJP, but these intervals include submission gaps and **are not summed kernel-busy time**. The alternating order is source-derived; the compact report stores per-arm samples rather than a separate ordered trial log.

Recorded preparation cost is0.367226s forward plus0.331798s VJP, total**0.699025s**, outside those timed calls. This is the candidate preparation interval, not a full end-to-end amortization result. Peak allocator usage was897,951,744B allocated and1,218,445,312B reserved, both below the4GiB bound. This checks allocator-reported peaks; it does not independently measure all driver/device allocations or establish whole-training fit.

Source scope: current bytes of the operation entry, graph scheduler, current fused-pack provider and inherited operation entry match the exact launched source map. Their named digest-addressed source archive sizes agree. The full launch/job source maps are equal; complete archive contents and transitive source closure were not rehashed. Capture metadata was read and hash-verified; its payload identity is joined from plan to result. The producer reports one independently hashed payload read; this readout read zero payload/DSO/archive bytes and made no GPU/framework/queue calls.

**GO:** prepare the bounded original graph-training integration and root-admitted matched screen. **HOLD:** global shapes/key capacity, capture amortization, training memory fit, actual objective/gradient integration, held-out quality, E2E gain,25% useful MFU and600 productive seconds. The native current arithmetic's absolute numerical qualification is separate; exact scheduling equivalence does not settle it. No global/performance-best promotion follows from this local screen.

CPU45/thread1/512MiB/120s readout consumed30,380B named source and347,586B metadata,0.00747s and24,576KiB peak RSS. Five corrupt-result controls reject nonexact gQ, missing timing sample, wrong ledger, oversized allocator peak and missing cleanup. The retained output includes all timing pairs, preparation deltas, source references and caps. No live GPU-owner or lease-release claim is made.
