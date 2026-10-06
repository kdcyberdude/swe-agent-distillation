# Q0A1025 math forward exception receipt: CPU proposal

**Status:** CPU prepared; no GPU, Docker, package, model, prior adapter, or manifest change. Parent owns any launch manifest, independent review, fresh lease, and outcome interpretation. The independent `reports/q0a1025math_stack_outcome_review.md` confirms the frozen forward gate failed and recommends a pre-teardown exception receipt plus mask-sampling boundaries. The initial `reports/q0a1025_exception_prelaunch_review.md` found a teardown-only classification bug; the adapter and tests here include the requested correction and require renewed review.

## Reason for the one-factor replay

The saved `Q0A1025MATH_STACK/trace_rank_*.jsonl` files end at layer-8 attention entry for ranks 0/1/5 and layer-7 prepend entry for ranks 2/3/4. `stack_rank_{0,1,5}.txt` places the former ranks in the frozen `sampled_mask` GPU-to-CPU check; `stack_rank_{2,3,4}.txt` places the latter in `destroy_process_group`. The frozen base probe logs an exception only after that teardown returns, so its original exception may be hidden. The saved `monitor_receipts/stop.json` records the parent's 120-second no-progress stop. These observations do not identify an original exception, native wait, collective, or kernel cause.

`adapters/qat_attention_1025_exception_probe.py` invokes the frozen stack adapter, which invokes the frozen base forward. It temporarily wraps `torch.distributed.destroy_process_group`: if Python is unwinding an exception, the rank writes and fsyncs `forward_exception_rank_{rank}.json` with exclusive creation **before** calling the original teardown. A clean forward followed by teardown failure produces a separate `teardown_exception_rank_{rank}.json` with teardown event/phase; other failures outside teardown use `pre_teardown` or `post_teardown` labels. The receipt contains UTC and monotonic time, local rank, exception type, bounded/redacted reason, up to 12 traceback locations without source text or locals, model source SHA from the existing unverified digest manifest, adapter SHA, and explicit no-optimizer/no-65K status. It does not dump environment variables, tensors, prompts, or full traceback source lines; the redaction pattern is limited, so reasons require inspection before external sharing. A pre-existing receipt is never overwritten. A write failure is reported by error type while the original teardown still runs. A second temporary wrapper marks `sampled_mask` enter/exit/error in exclusive `mask_sample_rank_{rank}.jsonl`, flushing each line without CUDA synchronization; it forwards identical arguments and return value.

The 1,025 synthetic IDs, selected positions 1,023/1,024, exact QAT checkpoint, rank-32/alpha-64 q/v LoRA, six-rank root FSDP2 policy, BF16 frozen base, train mode, grad-enabled math-only SDPA, no gradient checkpointing, explicit input/sliding masks and full-attention causal behavior, 60 mask checks, dense selected-score reference gate, allocator caps, output receipt, q/v/SDPA trace, and one-shot SIGUSR1 stacks remain in the frozen base/stack code. An exception record alone is diagnostic and fails the forward arm.

## Bounded resource proposal for parent review

- One run only, physical GPUs 0–5 exclusively; GPU 6 excluded. Parent first reconciles the previous unit and all leases, checks current process identities, then admits only with by-index free VRAM above 25/25/23/23/23/25 GiB and a 2-GiB physical reserve. Preserve the prior 21/19-GiB per-process allocator caps.
- Zero cgroup swap; five-second GPU, host and cgroup telemetry; 120-second no-progress stop after first layer boundary; hard 900-second unit and lease deadline; stop on OOM, swap, resource pressure, rank failure, or identity mismatch. Host RAM estimate 120 GiB with 40 GiB reserve, disk free at least 100 GiB, output quota 2 GiB, 16 CPU threads, no Docker or ports, matching the stack manifest.
- Use `torchrun --standalone --nproc-per-node=6 --max-restarts=0` with `QAT_LAB_GPU_LEASE=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, the new adapter path, `--phase forward --max-seconds 900`, and a **new** exclusive experiment output directory. Parent pins the source hashes and full command in its new manifest before launch. The new adapter rejects longer deadlines and backward.
- Preserve all six trace/stack/exception/pass files and unit/telemetry logs. A failed rank with a saved pre-teardown exception identifies its Python error type and bounded reason; a rank with no exception receipt but a teardown stack remains unresolved. No automatic checkpointing or other repair follows. Forward promotion requires all six complete 60-layer traces and frozen mask, finite score, reference, time, and resource gates.

## CPU verification and source pins

`pytest -q grpo_workstation_lab/tests/test_qat_attention_1025_exception_probe.py` passed **6 tests**. They check persistence before teardown, rank/source/time fields, exclusive creation and redaction, preservation of the original forward error when teardown itself raises, teardown-only classification after a clean forward, and mask marker/result behavior. `python -m py_compile grpo_workstation_lab/adapters/qat_attention_1025_exception_probe.py` passed. No GPU path was executed.

SHA256 values from `sha256sum`:

| Source | SHA256 |
| --- | --- |
| `adapters/qat_attention_1025_exception_probe.py` | `325bd607e6ae3738805d6436a3b2cf000d0a3a0811780b2f7827526c041c529e` |
| `tests/test_qat_attention_1025_exception_probe.py` | `aefb498cfd9ef923a1ae316a59c3b32202ad7f22c019c9f6abe12c62367d311c` |
| frozen `adapters/qat_attention_1025_probe.py` | `3990034631136e6037cf01abf35abfdd50e780222babbd6621c041af80c62694` |
| frozen `adapters/qat_attention_1025_stack_probe.py` | `c03b62459e3399856e4eb32947cad1537424cd35cef6a8129d211aa5fe1cc3cd` |
