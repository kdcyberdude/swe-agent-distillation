# NATURAL6 independent terminal review

**Verdict: infrastructure failure before the task request.** The exact monitor unit exited at its first tick because `lease_invocation.json` was absent. The parent stopped the owned service and telemetry, reconciled the lease, and cleaned its owned temporary directory. This run gives evidence of selected model residency, but **no task token, verifier outcome, adapter update, or model compatibility verdict**. It must remain a failed, costed attempt in the experiment registry rather than a successful serving probe.

## Bound run and chronology

- Experiment `VLLM30V2NATURAL6`; task #5 `fastapi_14301` one-token diagnostic was planned, but never admitted. Frozen manifest SHA-256 `7ff3d49c3ff2b1f990d3bc61065fb204ddc8a8ffdb1aee70098e2ada93ac0955` selected physical RTX 5090 indices 0, 1, and 5, port 8023, 900 s active runtime, 90 s stop timeout, 10 s reconciliation margin, zero swap, and 2 GiB per-GPU reserve. The independent prelaunch review was PASS for this bounded prospect, not a live-result certification.
- `admission.json` at 05:35:03 UTC reported selected GPUs free 32094/32094/31896 MiB, no selected compute processes, 222.61 GiB host RAM available, 688.93 GiB disk free, free port, and no active lab job. Existing GPU 6 processes were explicitly outside the allocation.
- `launch.json` records `systemd-run` success at 05:35:12.423820 UTC, invocation `f5562420b6fe42a7a67df23ff9ef887e`, main PID 581538. Its exact unit command included `RuntimeMaxSec=900`, `TimeoutStopSec=90`, `MemorySwapMax=0`, and `KillMode=control-group`.
- The parent started exact monitor and telemetry units at 05:35:27 UTC. The monitor exited status 1 that same second. Its traceback reaches `vllm30_v2_natural6_monitor_v1.py:66`, where `bound_launch()` attempts to read the missing `experiments/VLLM30V2NATURAL6/lease_invocation.json`. No completed monitor tick, pre-request attestation, resident promotion, or actor admission followed. `lease_run.py` prints the lease record to stdout, but no durable outer invocation receipt was present before support units began. This is a parent sequencing/receipt failure; the monitor correctly refused unbound operation.
- Three resident worker receipts were written for PP ranks 0, 1, and 2, each bound to the service invocation, with layer ranges `[0,20]`, `[20,40]`, `[40,60]`. They identify local Gemma 4 31B QAT checkpoint metadata, compressed-tensors/Marlin selected-tensor residency, zero loaded LoRA adapters, and rank-32 serving capacity. They explicitly say `full_resident_weight_equivalence_verified=false` and `actual_request_lora_checked=false`. The server was still initializing/compiling when stopped. These receipts establish only the recorded selected tensors and quantization structure, not full checkpoint equivalence or serving correctness.
- Journal shows the parent requested exact service and telemetry stops at 05:36:15 UTC. After the server remained in TERM drain, a client-requested SIGKILL of owned main PID 581538 occurred at 05:36:53 UTC; the unit reached terminal `Result=signal` at 05:36:54 UTC. That signal result is cleanup after the monitor failure, not evidence of a model crash. The actor unit was never started.

## Cost, safety, and terminal reconciliation

The persistent lease began `2026-09-29T05:35:12.428494+00:00` and was reconciled `2026-09-29T05:37:11.292538+00:00`: **118.864044 seconds × three reserved RTX 5090s = 356.592132 reserved RTX 5090 GPU-seconds**. This includes service startup, the failed support path, shutdown, and reconciliation. It is the defensible allocation cost; it is not generated-token time. The active service interval was approximately 102 seconds by journal timestamps. The declared maximum terminal reservation was 1000 wall seconds/3000 RTX 5090 GPU-seconds, which was not exceeded.

Telemetry has ten samples from 05:35:27.421 to 05:36:13.366 UTC; its sampled selected-GPU `memory.used` maxima are 13844/13844/14059 MiB for indices 0/1/5. It ends before the stop, so these are sampled maxima, not lifetime GPU peaks. Systemd reports unit `MemoryPeak=23747100672` bytes (22.12 GiB) and `MemorySwapPeak=0`. The telemetry's sampled unit swap was also zero. No actor request, generated token, reward, or update receipt exists; `capture/` is empty.

Independent read-only terminal checks found service and monitor `MainPID=0`, telemetry inactive, actor inactive, port 8023 closed, and the owned `/tmp/grpo-v2n6-u1000` absent. The shared state has no active lab job for NATURAL6. Selected GPUs 0/1/5 again had 32094/32094/31896 MiB free and no compute applications. Unrelated GPU 6 PIDs 75115 and 412693 remained present; this review did not mutate them. `Result=signal` and the monitor's failed state remain as diagnostic unit status, not live leases.

## Required correction before another lease

Persist the **actual outer lease invocation** (argv, return code, stdout/stderr or parsed lease, and provenance) atomically at the required `lease_invocation.json` path **before** launching monitor or telemetry. Check its creation and binding in a CPU-only parent-launch dry run, including a negative case that suppresses the file and confirms no support/actor progression. Keep the frozen monitor's fail-closed read. Then require a fresh exact-byte source/control review and new admission; the NATURAL6 evidence cannot be reused as a task execution. No case for extending the GPU runtime follows from this failure.

## Evidence and reproducibility

All paths below are under `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/`.

| Artifact | SHA-256 |
|---|---|
| `experiments/VLLM30V2NATURAL6/admission.json` | `84421bfc78268956b4c6b3ae783e2f7f942b294f61e290a4ef385c9eeccdc087` |
| `experiments/VLLM30V2NATURAL6/launch.json` | `432beba9a09410467bfaf60056eb22d9b7e757cd6329755236a9529e8047316d` |
| `experiments/VLLM30V2NATURAL6/parent_support_launch.json` | `e3ef7b330328dbde159b6ee7c988f32e9269fb7105aee07acab486feec5be8f1` |
| `experiments/VLLM30V2NATURAL6/monitor_unit.log` | `0da253646370cd110ba35cfa7b0227f8237b9ef942060d7b4839cda83db25063` |
| `experiments/VLLM30V2NATURAL6/telemetry.jsonl` | `d2669ba1f075475fc2f37dd4a9f7e18bcd915fa2c9c7b672d18d9d8920c2dc7f` |
| `experiments/VLLM30V2NATURAL6/unit.log` | `6f004457a9596b2bb2ac12ddfad5fea50fbbea0598b6adada20a4ea50fdeb3ac` |
| `experiments/VLLM30V2NATURAL6/parent_preliminary_terminal_summary.json` | `d70032926a70b5ddca42b64c6bf737755d2a3d8608e1efe3a75e4d352fc19a7a` |
| `experiments/VLLM30V2NATURAL6/resident/resident-pp0-582217.json` | `2d25db62e68f524901748bffd23e5635d63ccd00b9fa8fde79d47e27bc8eb383` |
| `experiments/VLLM30V2NATURAL6/resident/resident-pp1-582218.json` | `aa14ea392dc5d1c15d877a05b7896974176dccea13602cb891c1d6ba0f960bbd` |
| `experiments/VLLM30V2NATURAL6/resident/resident-pp2-582219.json` | `d32dee1f266656f3456ad57c51040972bd61edd47c0a472ecc2560b4d50a9046` |

Read-only commands used: `find experiments/VLLM30V2NATURAL6 -maxdepth 2 -type f`, `sha256sum` on cited files, `journalctl --user -u ... --since '2026-09-29 05:34:30 UTC' --until '2026-09-29 05:40:00 UTC' -o short-iso`, `systemctl --user show ... -p Id -p ActiveState -p SubState -p MainPID -p Result -p MemoryPeak -p MemorySwapPeak`, `nvidia-smi --query-gpu=index,uuid,memory.free,memory.used --format=csv,noheader,nounits`, `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits`, `ss -ltnH '( sport = :8023 )'`, and explicit path-existence checks. No GPU, Docker, unit, lease, or shared-state mutation was performed by this reviewer.
