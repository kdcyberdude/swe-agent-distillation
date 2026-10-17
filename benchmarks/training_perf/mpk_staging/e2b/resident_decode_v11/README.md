# B1 resident greedy E2B decoding, v11

CPU implementation only: no scheduler/device execution, model tokens or GPU trace
have been produced. Stage4, queued candidateV4, V9 and V10 remain unchanged.
The existing ONEPASS full-model numerical/token/trace gate is a prerequisite;
this proposal cannot be admitted by passing its CPU fixtures alone.

The patch adds actual persistent task callbacks130/131, host registrars and MPK
Python builders.130 partitions original BF16[1,262144] softcapped logits into256
tiles of1024. Each128-thread callback reduces to FP32 maxima and int64 indices;
conversion of represented BF16 to FP32 is exact.131 reduces the256 partials
and writes a SEPARATE int64 next-token tensor. Equal finite values select the
lowest index, matching the installed native Torch GreaterOrNan finite-domain
rule. Nonfinite logits trap and fail the unchanged finite-quality gate rather
than silently selecting a substitute token. No model arithmetic/precision is
modified; NaN/Inf argmax is outside this finite-logit qualification domain.

Compile selection is explicit `runtime.compile(resident_greedy=True)` and emits
MPK_E2B_RESIDENT_GREEDY only after B1/singleGPU/SM89or120/original32K controls,
no speculation/NVSHMEM, disjoint contiguous actual int64 controls and disabled
legacy per-task profiling are checked. Default ONEPASS behavior is unchanged.
A second call to a selected resident runtime is rejected before device access;
new independent requests require a fresh quiescent runtime until reuse is
separately implemented and qualified.

`model_decode.decode` receives a fresh REAL PersistentKernel, original bound
native model/KV DTensors, original attached BF16 logits output, config and native
first token. It uses the sealed actual E2BLowerer for35layers, attaches device
control buffers, appends the two argmax task kinds, compiles, and calls the real
runtime EXACTLY ONCE. No fake executor, substitute weights or host argmax/token
loop exists. It copies final state/tokens/trace only after stream completion.
A new admitted resident constructor/adapter is still needed; the existing shared
profiling factory deliberately cannot be reused unmodified. Actual original
weights, attention semantics and contiguous KV export stay with the preceding
native-prefill integration. This file does not load weights or construct vLLM.

The resident scheduler uses the existing initialized END marker for startup.
Native prefill has already sampled token0, so generated_count starts1. If that
token is EOS1/106/50 or the allowed total cap is1, the initial scheduler END
terminates without a model step. Otherwise it launches BEGIN. On each real END,
only its handling scheduler appends next_token, increments count, updates current
token and absolute position, checks natural EOS then cap, and publishes the next
BEGIN using the original release queue operation. Other schedulers observe each
BEGIN through the original acquire queue and increment their iteration counters.
At stop the existing terminate_schedulers path terminates every worker/scheduler.
The final sampled token need not be consumed by the model, matching native
max-token/EOS semantics. EOS1 has stop_reasonNone;106/50 retain the token ID.

Total generated cap ismin(original<=512 cap,32768-prompt_length), INCLUDING the
native first token. At most511 full model iterations occur. Owner KV append sees
positionsP,P+1,...; all20 shared-KV readers continue using their original owners.
No model step consumes a position beyond32766 when the final sample fills32K.
The final position points to that unconsumed last sampled token, at most32767.

Memory ordering and dependency restrictions:
-131's single thread0 stores next_token and fences before the existing worker
 release-counter/queue publication. The receiving scheduler acquires readiness.
-Host initialization requires the exact complete35-layer counts PLUS256partial
 and1final tasks (20,424total), and exactly ONE END event with ONE producer,
 necessarily131. This avoids assuming acquisition through arbitrary multi-leaf
 release-only aggregation. The new graph must also receive independent canonical
 dependency/alias validation after actual C++ generation.
-The END scheduler stores output/count/token/position/trace, then __threadfence
 precedes the existing atom_add_release_gpu_u64 publishing BEGIN. The next worker
 and broadcast schedulers use existing acquire queue reads/barriers.
-Event counters are initialized once, then existing num_triggers×iteration
 thresholds support reuse. Task iteration IDs and queues remain64-bit; iterations
 are bounded0..511. No host reset or alias cycle is inserted inside the DAG.
-Graph BEGIN fanout must reach every scheduler before its assigned work can
 contribute to the unique END. Actual barrier/progress/occupancy trace remains
 mandatory; these source arguments are not a GPU forward-progress proof.

Legacy profiling is compile-time REJECTED for this selection.20Ktasks/token×512
exceeds the current per-worker8191event/13-bit counter and32-bit timestamp limits.
A bounded external int64[512,4] device END trace records64-bit globaltimer,
iteration, pending position and sampled token. It is not a full per-task trace.
Resident delivery still requires this real trace plus the primary's external
CUDA kernel-lifetime trace showing workers/schedulers remain resident across
multiple decoded tokens, alongside the already-required first-step ONEPASS trace.
No trace is fabricated or inferred from compilation.

Nine CPU source/semantic safeguards pass (eight original plus the separate
single-request relaunch check); a clean stage4 patch-apply check passes. They
cover native finite tie rules, cross-tile ties, all EOS, first-token counting,
remaining context, source memory-order guards and no host per-token launch.
CPU algebra fixtures are not generated model tokens or compiled task evidence.
CPU nvcc callback/control instantiations passed SM89 andSM120 (about1.25s,
146MiB RSS,304 dependency hashes each). Real host registrar/fullgraph code
generation and complete scheduler resource compilation remain pending. `compile_tasks.cu` is a compile-only instantiation
through real TaskDesc/RuntimeConfig interfaces, with no host/device execution.

Missing and explicit: sampled RNG/temperature>0/top-p, Qwen trainedMTP/recurrent
state,31B original QAT extension, live cancellation/resumption, request batching,
concurrent same-module runtime ownership, vLLM scheduling/sampling integration,
full quality and exactly600s matched performance. This is B1 greedy E2B native
prefill plus proposed resident model decoding, not a complete serving pipeline.
