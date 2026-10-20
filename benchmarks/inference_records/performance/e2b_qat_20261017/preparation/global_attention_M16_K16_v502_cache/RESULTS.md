# Independently closed device-hidden M16/K16 compilation

The originalCPUjob exits0 without timeout/resource violation after12.648565s.
The independent closure verifies all17source pins, both exact native/candidate
host bindings and all four compiled targets/artifact hashes. Its41-file archive
contains2,219,552bytes. The whole native kernel AST remains unchanged.

|Binding|SM89shared bytes|SM120shared bytes|Warps / stages|
|---|---:|---:|---:|
|QualifiedM32control|98,304|98,304|4 /3|
|M16/K16/full512values|49,152|49,152|4 /1|

All four explicit-target compilations use BF16input/FP32accumulation MMA and
fit the101,376-byteper-block limit. NoCUDAdevice was exposed, noCUDAmodule was
loaded and no kernel, model or numerical comparison executed. Smaller shared
storage alone does not establish register residency, achieved occupancy or speed.

The original four-case near32KFP64/timing operation and its independent closure
are now prepared in[GPU_contract.json](GPU_contract.json), with seven rejection
tests and exact controller replays. They preserve every original error/finite/
own-graph gate and the at-least1.10M32/candidategraph threshold on both large
shapes and both cache states. More KVloading and less query reuse may outweigh
the lower reservation. No automatic serving, quality or MFU promotion follows.
