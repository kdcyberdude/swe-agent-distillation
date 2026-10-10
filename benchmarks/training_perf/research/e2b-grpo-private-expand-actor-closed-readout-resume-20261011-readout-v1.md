# Actual private-expand actor screen

Both native and candidate requests completed, and queue C0 exited 0 at 2026-10-10T22:15:03.483141+00:00 (118.320 s). This is a real classic actor/graph/request integration screen, with source and compact runtime evidence joined; it does not measure a complete GRPO cycle.

| Arm | Generated tokens | HTTP request wall | Descriptive tokens/s | Startup | Arm wall |
|---|---:|---:|---:|---:|---:|
| Native | 408 | 6.207558682 s | 65.7263 | 39.0594 s | 63.1281 s |
| Candidate | 340 | 5.424145721 s | 62.6827 | 31.4549 s | 54.1606 s |

The candidate/native descriptive token-rate ratio is 0.953692 (-4.6308%). Different sampled completions and a single native-then-candidate run prevent a matched speedup claim. First exact q difference is index 3; first token difference is index 75 (IDs 5830/14260 after 75 identical tokens). These are arithmetic diagnostics; they do not establish an error or quality loss. Per-arm `committed_token_and_q_exact_across_arms` is trivial because each process has one internal original arm.

Actual HTTP, native terminal, sampler commit/index/q and original prompt joins passed. The native/candidate graph witnesses cover 408/340 model, RNG and wrapper calls and 407/339 actual graph replays, with stable decode input addresses and restored observers. Both actual classic constructors and graph profile/capture methods ran. Candidate binding was installed and immutable before profile/capture; eligible calls were 548, fallback calls 1562 at startup and 1984 at the final witness. These are Python eager/warmup/capture counters; graph replays do not execute them and they do not measure replay kernel share or qualify represented actor operand accuracy.

Both logs show successful request and witness RPC before owned SIGTERM shutdown at line 148. Native EngineDeadError begins at lines 162–169 after shutdown; no prior local error appears. The candidate shuts down without that error. Both retained stop lists include their API and engine PIDs, and final GPU0 owners return to the baseline Xorg owner. Root separately reported released queue leases; this readout does not perform a fresh live lease check.

The request clock includes public HTTP, prefill, decode, head/sampler, observation and pre/post owner/resource gates. It excludes startup, activation, tokenize/reset/arming, later witness retrieval and cleanup. Sampled RSS/VRAM stays within declared limits, but exhaustive peak coverage and broader fit remain unqualified. Energy, MFU and bandwidth are unknown; no tool execution, reward, K6 rollout, learner or optimizer update was performed. Numerical, performance, quality and whole-cycle promotion remain held.

[Compact evidence and exact pins](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-grpo-private-expand-actor-closed-readout-resume-20261011-readout-v1.json) · [CPU readout proof](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-grpo-private-expand-actor-closed-readout-resume-20261011-proof-v1.py)

Verification: twelve metadata gates and four corrupt-record controls; CPU44/math1/empty CUDA, 0.0362 s, 3,632,793 B source/metadata. Zero model/header/DSO/trace/archive/tensor/framework/GPU reads. Source scope checks nine selected current files and joins the native runner digest to the issued source map; full root126 source admission is reused.
