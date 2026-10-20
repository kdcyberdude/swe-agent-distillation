# M16/K16 rejected by the unchanged operation speed gate

Both original58-pinGPUjobs complete with exit0 and no timeout/resource
violation, after37.127186s onSM120and36.345692s onSM89. The61-pinindependent
CPUaudit completes with exit0 after23.385710s. Fresh represented-inputCPUFP64,
all four original cases, full finite outputs and own eager/graph words pass.

|Architecture|QualifiedM32 / candidate graph ratios, two shapes × two cache states|
|---|---|
|SM120|0.698365,0.698180,0.690399,0.690745|
|SM89|0.734898,0.733329,0.732923,0.729658|

The candidate is approximately1.43–1.45times slower onSM120and1.36–1.37times
slower onSM89. Every ratio fails the predeclared at-least1.10gate. The smaller
shared reservation therefore does not justify a model/serving trial. No cause
is inferred from capacity alone, and no register-residency or hardware-ceiling
claim follows.

[closed_operations_v502_cache.json](closed_operations_v502_cache.json) and
[complete_operation_retention.json](complete_operation_retention.json) retain
the original verdict. An independent GPU-hidden readback verifies all eight
generated output files against the CPUaudit hashes without changing original
tensor bytes or permissions. The62-fileCPUarchive contains443,997bytes.
Original GPUrecords, snapshots and all failures remain; tensors/caches stay
onAlex. No arithmetic, quality or useful-MFU gate changes, and no model job is
admitted.
