# QATSERVICEV4 parent support CPU candidate

**Status:** CPU candidate frozen for independent prelaunch review. No GPU, Docker, systemd unit, or model was launched by this work.

V4 fixes the V3 launch ownership counterexample. A successful support-unit `systemd-run` return must contain exactly one matching unit name and invocation ID. The helper saves that return in a create-only receipt, then requires the live unit's invocation to match before it writes an owner receipt. For the service, it binds the `lease_run.py` stdout to the durable inner `launch.json` systemd return, frozen manifest/source hash, GPU UUIDs, port, timeout, and launch PID. The owner receipt links the attempt and return receipts by SHA256. Stop rechecks those links and the current exact invocation; a later same-name invocation cannot satisfy the terminal proof.

If launch times out, returns nonzero, or its returned invocation does not match the observed unit, V4 writes an unresolved marker and does not claim or stop a same-name unit. A timeout cannot itself prove which invocation, if any, was created. Parent reconciliation of the marker is required. V4 retains V3's conservative stop receipt behavior, including rechecking exact terminal ownership on repeated stop.

## Frozen files

| File | SHA256 |
| --- | --- |
| `orchestration/qatservicev4_parent_support.py` | `c0c8ea61498aa772712ef2b75a479382f3d1fbcbb81978b8adaa9ff6a822fa75` |
| `configs/qatservicev4_parent_support_plan.json` | `14688e2b2874180c4e098a53a340bd5d1b54552a87489a3ce6e986f1ba1fbc99` |
| `tests/test_qatservicev4_parent_support.py` | `797d77e378020b958ee07946aa5e42e748101efc375de0bd5f29e466b138c1ee` |

The plan's 10 source pins match current files, and the frozen QATSERVICEV2 manifest hash matches `d349728c5d031db6fce34ed54323126b4f09e0e19ac012a44d417cb6806bb256`. V2/V3 sources and the QATSERVICEV2 evaluation service were not modified.

## CPU evidence

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m unittest grpo_workstation_lab.tests.test_qatservicev4_parent_support -v`: **8/8 passed**. Faults include successful return A with current A; successful return A with current B; launch timeout after A with current A or B; stop receipt omission; repeated-stop turnover; lease inner receipt and PID validation; and malformed/duplicate returned invocation. The A/B cases leave no B owner or stop call. `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev4_parent_support.py --dry-run` returned `manifest_sha256_matches=true` and the two exact support-unit names. Dry run does not execute full live preflight.

## Live admission limits

Independent review must inspect the V4 source and tests before any live launch. The helper still uses the frozen QATSERVICEV2 service with RTX5090 GPUs 0/1/5, port 8023, 7,200-second service cap, rank-32 serving capacity, and the original QAT checkpoint. The telemetry and promotion units have separate CPU/RAM caps outside the GPU lease; parent must account for them. A stop receipt covers exact unit termination only; parent must independently verify post-stop GPU, port, TMP, and lease state. The V2 service does not provide GRPO behavior probabilities.
