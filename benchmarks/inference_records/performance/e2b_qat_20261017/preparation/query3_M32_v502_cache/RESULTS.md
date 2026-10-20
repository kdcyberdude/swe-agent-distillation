# Independently closed three-query M32 operation

The original35-pinGPU0/SM120andGPU2/SM89jobs exit0 without timeout/resource
violation after20.121038s and21.983177s. The38-pinindependentCPUclosure exits0
without timeout/resource violation after18.516545s. Fresh CPUFP64 from the
original representedBF16inputs agrees with the GPU-written reference; every
saved sample/error metric and ten-sample median rederives under unchanged
limits. All nine numerical cases pass on both architectures. Full outputs
are finite and each backend's own eager/graph output words agree.

| Architecture |Near32Kq3contexts|Native / M32 graph, evicted|Native / M32 graph, warm|
|---|---:|---:|---:|
|SM120|64|0.906948|0.903005|
|SM120|80|0.993214|0.992348|
|SM120|128|1.100361|1.105406|
|SM89|64|1.143655|1.142534|
|SM89|80|1.252464|1.264109|
|SM89|128|1.079235|1.079641|

OnlySM120/count128andSM89/counts64,80pass the predeclared1.10gate in BOTH
cache states. In particular, SM120/count64is slower and SM89/count128does not
pass the original10%threshold. No blanket switch or threshold change follows.
The128-contextSM120margin is narrow; this operation result is not a measured
whole-model gain.

[closed_operations_v502_cache.json](closed_operations_v502_cache.json) is
authoritative. The exact original controlled-retrieval31,485-token input and
physically disjoint KVpages remain onAlex, along with generated tensors/caches
and their independently read hashes. This is operation evidence, not current
ADK actor inputs, measured query-shape frequency or population task quality.

Before any serving proposal, qualify mixed1..3query groups and zero-query
metadata padding, preserve native dispatch outside the measured architecture/
count guard, and run a fresh combinedMTP2/M32/q3model branch/committed-position
witness. The original600s/all-ten-minute>50%, full quality and equivalent-quality
whole-job requirements remain open. No model or serving job is admitted here.
