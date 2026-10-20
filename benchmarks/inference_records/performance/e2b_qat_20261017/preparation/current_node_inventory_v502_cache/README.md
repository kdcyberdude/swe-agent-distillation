# Graph-node inventory with rejected measurement-clock attribution

This read-only CPU inventory uses the completed V597 five-second node capture,
130,228,224 bytes, SHA256
`a5d7ca7009760396575aac9960305c3ec463534511b14d3191f1a0d641f2eb5f`.
The existing tested node reader clips execution to the recorded interval
`[0, 5000573227]` ns and rejects whole-graph spans. Its full output is in
[node_inventory.json](node_inventory.json). The run itself exited zero without
timeout. Its separate original strict campaign closure exited1 at the clock
check requiring the capture to lie inside the intended measured interval.
The [original rejection and clock metadata](clock_join_rejection.json) remain
explicit. This inventory does not replace that closure or qualify any
performance result. Its kernel categories cannot be assigned to the intended
steady measurement phase from this evidence.

Marlin contributes 35.92–51.24% and attention 34.38–49.48% of summed named
kernel duration across the six cards. These sums include graph interiors, can
overlap and are not wall-time fractions. Recorded activity unions cover
96.79–98.58% of the capture; activity is not useful MFU. Many launch identities
are partial and remain explicit. No CPU-gap or target/draft attribution follows.

The common large attention specialization still reserves 100,608 shared bytes
with 255 registers/thread and 128 threads/block. This preserves the concrete
resource hypothesis from the earlier trace. The rejected full-value M64/K16
and split-value candidates remain rejected. A distinct smaller M16/K16,
four-warp/one-stage specialization can first be compiled without a GPU to check
actual storage and registers. Smaller query tiles reduce reuse and can be
slower despite lower reservations; no GPU test, expected speedup, numerical
qualification or serving change is admitted by this inventory.

The native MTP2 screen is a separate current-control experiment. Source pins,
model inputs, original acceptance/quality rules and all six-GPU work/error
guards remain unchanged. Profiling overhead, dynamic request histories and the
five-second scope prohibit treating this capture as a sustained MFU result.
