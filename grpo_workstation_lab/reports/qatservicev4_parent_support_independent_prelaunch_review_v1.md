# QATSERVICEV4 parent support independent prelaunch review

**Decision: PASS for the CPU parent-support ownership contract, conditional on fresh parent resource admission.** This approves the versioned support helper for a bounded QATSERVICEV2 evaluation-service attempt. It does not claim a live service, task result, GRPO behavior probabilities, adapter update, or 65,536-token execution. I launched no GPU, Docker container, model, systemd unit, or model request and edited no implementation file.

## Frozen inputs and independent checks

| Input | SHA-256 |
| --- | --- |
| `orchestration/qatservicev4_parent_support.py` | `c0c8ea61498aa772712ef2b75a479382f3d1fbcbb81978b8adaa9ff6a822fa75` |
| `configs/qatservicev4_parent_support_plan.json` | `14688e2b2874180c4e098a53a340bd5d1b54552a87489a3ce6e986f1ba1fbc99` |
| `tests/test_qatservicev4_parent_support.py` | `797d77e378020b958ee07946aa5e42e748101efc375de0bd5f29e466b138c1ee` |
| `experiments/QATSERVICEV2/manifest.json` | `d349728c5d031db6fce34ed54323126b4f09e0e19ac012a44d417cb6806bb256` |

I independently rehashed the plan's **10/10** source pins and the frozen QATSERVICEV2 launcher's **35/35** source pins; none differed. The actual CPU `preflight()` passed with mocked dormant units and checked the private 0700 artifact directory, frozen manifest, exact service and support commands, all ten pins, and absence of prior V4 parent receipts. This mocked-unit check is not a live process or resource check. The existing V2 activation component's 11 tests passed again in 6.363 seconds. The V2 launcher, attestor, promotion, telemetry, and V4 parent helper dry runs all exited zero.

Commands:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m unittest grpo_workstation_lab.tests.test_qatservicev4_parent_support -v
# 8/8 passed
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev4_parent_support.py --dry-run
# manifest_sha256_matches=true; exact telemetry and promotion unit names
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev2_cpu grpo_workstation_lab.tests.test_qatservicev2_activation_cpu -q
# 11/11 passed
```

I also ran an independent temporary-directory/fake-`Ops` injection for both the support telemetry unit and the service lease. In each case, successful launch return A with current same-command invocation B, and timeout after attempted A with current B, produced an unresolved receipt and **no** B owner, stop call, or success stop receipt. Four injected cases passed. `stop()` rejected every ambiguous attempt. The service injection used a durable inner `launch.json` containing A and lease stdout; it confirms that the service path also refuses A/B turnover. The checked source binds successful support `systemd-run` stderr to exactly one unit/invocation, and binds the service's lease stdout to the inner launch argv, manifest/source hash, GPU UUIDs, port, timeout, and launch PID before saving its returned-invocation receipt. `identity()` then requires that exact returned invocation; `stop()` revalidates attempt/return/owner hashes and terminal invocation. The V3 false-success stop receipt and A/B owner counterexamples did not reproduce. A timeout without a trustworthy return deliberately remains unresolved for parent reconciliation; it is never treated as proof that the attempted unit is safe to stop.

The exact evaluation binding is the **existing** Gemma 4 31B QAT W4A16 checkpoint, V2 launcher, PP3 RTX5090 GPUs 0/1/5, localhost port 8023, configured `max-model-len=65536`, rank-32 *serving capacity* with no loaded adapter, and capture-disabled V2 activation with selected-resident attestation. The manifest reserves 7,200 service seconds plus 90 stop seconds and zero Docker slots. Separate telemetry and promotion units have 7,200/360-second caps, CPUQuota 100%, MemoryMax 2 GiB each, zero swap, and 20-second stop caps. The parent's fresh admission must include these support-unit resources outside the service lease.

## Live admission and completion limits

Before `--execute`, parent must reconcile all live leases, selected GPU processes/free VRAM, unrelated GPU6 work, CPU/RAM/disk, port 8023, and exact pre-existing service/support unit states. The helper's dry run and mocked preflight do not establish those facts. After launch, parent must require the real promotion/selected-resident witness and a controlled, separately reviewed OpenScience V6 task lease. After stop, independently prove exact units, selected GPUs, listener, private TMP and shared lease clear; V4's stop receipt proves only owned-unit termination. If an attempted unit has no trustworthy returned invocation or an unresolved marker, preserve the marker and reconcile its live process without stopping a same-name later invocation. The V2 service remains evaluation-only: it cannot supply GRPO behavior-policy probabilities for the primary reproduction.
