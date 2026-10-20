# Mixed and padded metadata for the unchanged q3 operation

The independently closed parent q3 operation passes all nine original numerical
cases on both architectures. Its fixed speed gate admits only SM120/count128
and SM89/counts64,80 as candidate shapes. Preserve those positive and negative
timings; this numerical-only extension does not repeat them or expand the
shortlist.

Execute two missing cases with the exact same q3 helper, native kernel,
represented BF16 inputs, complete valid31,485-tokenKV, FP64 limits and
whole-output finite/own-eager-graph-word checks:64contexts with mixed1..3queries,
and128metadata slots with64activeq3contexts/64zero-queryslots. Unused page
slots retainNaNs. Fresh CPUFP64 independently rederives every saved coordinate
and original error metric. Reuse unchanged, byte-verified ten selector tests,
seven rejection tests and parent timing evidence.

Each originalGPU0/SM120orGPU2/SM89operation uses4CPU,24GiBqueue/22GiBDocker,
16GiBaddedGPUcap,380schild+20scopedcleanup/420swhole; noGPU6. The independent
CPU1/8GiB/480s closure retains both attempts before reading numerics. Existing
FIFO and owners take precedence. Tensors/caches stay onAlex. No model,
serving, new timing/MFU/power/bandwidth, quality or automatic successor claim.
