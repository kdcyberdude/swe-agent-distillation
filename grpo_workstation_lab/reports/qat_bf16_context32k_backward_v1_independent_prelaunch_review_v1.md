# BF16CONTEXT32KBACKWARD1 independent prelaunch review

**Rejected.** One P1 prevents conditional prelaunch approval. Frozen source and prior failures remain unchanged.

## P1: original launcher and effective bounds are not established before CUDA

At [qat_bf16_context32k_backward_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_bf16_context32k_backward_v1.py:74), the gate checks a copied Invocation, the self-cgroup leaf, and an arbitrary PID's start ticks. It does not bind that PID to the original unit/cgroup/command/Invocation or verify effective resource and lifetime controls.

The real entry accepted a synthetic receipt naming actual PID1/start45, `/sbin/init` in `/init.scope`, after validating the actual unchanged83-source map and frozen manifest. Both a user app.slice fixture and a wrong system.slice fixture reached the first CUDA-operation sentinel. Incorrect CPU/memory/swap/runtime admission fixture fields were ignored. CUDA stayed uninitialized; only temporary receipt fixtures and new reviewer evidence were written. [Reproduction](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD1_INDEPENDENT_CPU_REVIEW1/ownership_fault_repro_result_v1.json) SHA `19ba471f089ff77980632bd1d37774ed52f2dd57d4e0dbda279ef01f167593dd`.

A new version must validate the actual original process/unit/worker membership and effective16CPU/200GiB/noSwap/3600+90/restart/KillMode controls before CUDA, with a real-entry negative regression.

## Independently checked

- All84 live pins and read-only archives match, including the manifest; runtime83 contains the unchanged learner72 map.
- Four focused CPU controls passed; real Gemma BF16 meta dry-run passed with CUDA uninitialized.
- Actual source uses32768 synthetic tokens (16384prompt+16384actions), BF16 rank32/alpha64 factory2, attention2, existing pageable CPU activation storage, checkpointed BF16 softcap head chunks128, and a full loss backward. Global reduced q/vB gradient checks, initial zero A gradient, frozen-base gradient exclusion and sampled sentinels follow.

Those CPU checks do not establish full-model CUDA/FSDP backward, memory fit or policy parity. Replay4 numerical failure remains failed. No optimizer, update, GRPO, K6, training or resource authority is qualified.

## Exact bindings

Package SHA `8e24b7a41e7a83fd606ef26ea76bfa8285227d66a20e9ac28136f290ee3bbeb2`. Manifest SHA `331c3607b7980405cf13b01e28eeef2dbe71b38c1ce8f64b93c28a4724857017`. Full maps and command/evidence hashes are in the JSON review.
