# VLLM30V2NATURAL3 independent CPU prelaunch review

**Verdict: scoped PASS for one bounded, parent-authorized natural one-token diagnostic after fresh lease and resource reconciliation.** This is source and CPU preflight evidence. No NATURAL3 GPU service, Docker environment, GRPO update, or 32,768-input plus 32,768-output generation was executed in this review.

## Exact-byte closure

I independently read the current source, frozen plans, and installed vLLM source pins. The external controls' 12 referenced file hashes all matched their current bytes, including manifest `018c06397c81c43025fc18c3f0e3e61657fa2156f11c8e5529c9f1f915b1dc88`, model hash preflight receipt `ddc360869adfab1a5fb06189bbf572dcf89a7de63cacb88eaf409e4b04558115`, actor plan `953c72a69ea33e606671c9553bc27bc72b4f76671c2222c909def52a00b0f31d`, live gates `e67b1123eae9103c539de0b4dd6f06d340f6ade71642d994634223ebd4a29c34`, and monitor `f5fa2483b16b1e6e217fc362e0235b5700c2f8bae49fb9b241a02258715a79ed`. The external controls file itself is SHA `774fd1d2d036cc04dcbd266ea19418de930bf687d33be0f7d08b241e010c45bf`. Actor, admission, and witness source hashes match the actor/live plans. The report `natural3_serving_witness_cpu_v1.md` is SHA `738006cbdbb6d5c13345f7f91c137ff94b9373a186eb0632f6124a29741f7e2d`.

The V4 resident helper is SHA `ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc`, hook `c17aecc3e06408cee15e1d27b7ab45a312cb5d2a01e79cb2fa7dffe1f9a5a655`, staged worker `65e3bc2f980bcd0a57de83d416c45ad4a79eb832980c7d09553d3044721d48f1`, activation overlay `5f40b1dfcd102c0b90db6a8e1e243fd8a4fc7342ca4c510b5aa34e793c6e5140`, launcher `7bbd08dc35edc1024fc08e6ddd87f5fe6f61fc8b621caad0a075b1efec981c4c`, and live witness `3aa076db2575b1a907c4d9f110bbb65c769ce0a2e08f8677cbadcf0754f46ff1`. The hook imports `BOOT_ID` from activation V4, which matches the overlay's process-local boot identity. The opt-in staged import in a separate pinned virtual-environment process loaded both target modules and wrote one activation plus two staged-module receipts with the same boot ID.

## Correctness and safety assessment

- The inserted finish hook runs on `scheduler_output.finished_req_ids` before `_remove_request` on the staged worker. It does not treat preemption as finish. The hook requires the request ID registered before `lora_state.add_request`, the same rank/PID/boot/invocation, zero loaded/request LoRA, and unchanged selected live base tensors and bounded packed/scale samples. It writes one create-only post receipt per PP rank with native ID and prior receipt hashes. The witness rejects missing, extra, foreign-ID, stale, or changed post receipts and checks the one native/HTTP token join.
- The resident guard preserves exact Gemma4 outer, language, and text model classes; PP partitions; compressed-tensors W4A16/Marlin structure; selected source/live byte equality; and zero adapter. It expects `requires_grad=True` only for the two selected serving RMSNorm weights and `False` for selected shape, packed, and scale parameters. This serving metadata check is separate from the still-required frozen learner-base proof. Selected tensors and bounded quant samples are partial resident identity evidence, not full loaded-weight equivalence.
- The monitor automatically starts the pinned post witness when it first sees `natural_join.json`. It checks owned-service health, selected GPU ownership and 2 GiB free reserve, and guard failures while waiting. It exact-stops the owned server on a valid all-PP attestation, nonzero witness exit, interrupted probe without a result, or 30-second timeout. Tests cover those paths. The 300-second resident promotion, 500-second actor admission/start, 360-second actor unit, 895-second monitor, and 900-second server caps remain in the frozen controls. The monitor and helper target only the named NATURAL3 units and private temporary directory.
- The dry-run used the existing `models/gemma-4-31b-it-qat-w4a16-ct`, PP3 on physical GPUs 0/1/5, `--max-model-len 65536`, `--enable-lora --max-lora-rank 32` with no adapter loaded, and `--logprobs-mode raw_logprobs`. It reported an 85-byte maximum IPC socket path under private `/tmp/grpo-v2n3-u1000`. These are configured limits, not proven full-length execution or trainability.

## Independent commands and results

From `/home/kd/Desktop/proj/gemma_swe`:

```sh
python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_resident_identity_v3.py grpo_workstation_lab/tests/test_vllm30_v2_resident_hook_v4.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_post_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_promotion_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_contract_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_cpu_v1.py
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural3_resident_launcher_v1.py --dry-run
```

Observed: **52 passed in 1.20 seconds**; dry-run exit 0 with the configuration above. A CPU-only, opt-in subprocess import of the staged `vllm.v1.worker.gpu.model_runner` and `vllm.v1.engine.output_processor` exited 0 and wrote all three activation/import receipts. `benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural3_live_witness_v1.py --help` exited 0 in 0.94 seconds with peak RSS 633,136 KiB; the actual witness under the monitor's 1 GiB cgroup remains untested.

## Live gates still required

Before launch, the parent must reconcile unrelated jobs, exact units, leases, selected GPU processes/free VRAM, host pressure, storage, and private root state. During the one bounded run, success requires all three resident receipts and promotion by 300 seconds; exact actor admission/start by 500; one native worker/terminal/HTTP token join; all three same-ID native finish receipts with unchanged selected identity; automatic post attestation; and exact unit/lease/temp cleanup. A missing finish receipt or any guard failure is a recorded failure. This diagnostic provides no six-attempt group, binary SRE reward, optimizer update, checkpoint/resume, compaction, full 32K+32K qualification, or held-out task result.
