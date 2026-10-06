# QATSERVICEV6 witness binding repair CPU candidate

Status: CPU candidate, no GPU or task launch. Independent review and fresh parent resource admission are pending.

V5's exact service loaded and opened its listener, but promotion failed because the reused NATURAL14 witness emitted its module-level `PRE_SHA` (`cedf102a...`) while V5 had the correctly pinned QAT receipt (`2a3e7954...`). The service was stopped through its reviewed exact-PID helper and its shared lease reconciled. [The failure analysis](../experiments/QATSERVICEV5/parent_promotion_failure_analysis.json) links the original invocation, configuration, promotion failure, and controlled-stop receipt. No observed model request or native task ran on V5.

V6 preserves the bounded PP3 evaluation configuration and uses a new service, output, activation environment and private TMP marker. Before calling the unchanged witness's `attest_pre`, it now binds `witness.PRE_SHA` to the launcher's pinned QAT receipt. This is the functional change from V5. The full-file SHA256 receipts are byte-identical copies of V5's post-reboot evidence; V6 does not claim a new full-file hash operation. Current device/inode/size/mtime are checked against those receipts.

The new regression tests call the real NATURAL14 `attest_pre` and V6 `attest_snapshot` over archived V5 activation/import/resident receipts, with injected CPU process/lease/environment snapshots. They start with the old NATURAL14 digest, require the QAT digest in the result, and reject a modified receipt. They do not replace the witness with a success mock.

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev6_eval_v1 grpo_workstation_lab.tests.test_qatservicev6_witness_binding_v1 -q` passed 14 tests. Launcher, parent helper and telemetry dry-runs passed with `/usr/bin/python3`; attestor and promoter dry-runs passed with `benchmarks/.venv/bin/python`. Initial attestor/promoter dry-runs using `/usr/bin/python3` failed before execution because that interpreter lacks torch; the saved launch plan uses the correct benchmark environment. The parent plan's 11 source hashes and manifest digest match.

The native [V9/QATV6 binding manifest](../../openscience_workstation_lab/experiments/OPENSCIENCEREALTASKV9QATV6LIVE1_LEASE/manifest.json) is pending independent review. Its current SHA256 is `15e88814d3efdd5e0a7f234b7748c63d4200fb1f25f30089c5318bf7df246bba`. V9 implementation code is unchanged from its independently reviewed V5 binding. The new manifest uses only canonical #9 `fastapi_14492`, three steps, 2048 output tokens, one Docker slot, 3600 seconds plus 90 seconds to stop. The output root has not been created. Live promotion, selected-resident attestation, remaining service lifetime, source/lease checks and final approved-manifest bytes must pass before launch.

V6 service limits remain GPUs0/1/5, port8023, 7200+90 seconds, 48 GiB estimated RAM plus 32 GiB reserve, zero swap, and no automatic retry. This package does not qualify an optimizer update, K=6 collection, compaction or the 32768-input plus 32768-output stress call.

| File | SHA256 |
| --- | --- |
| `adapters/qatservicev6_launcher.py` | `b0738ea3b8653f21d2acbc3acbab899115ca19010d15fdd398412f5a8963409b` |
| `adapters/qatservicev6_attest.py` | `106ca5e6614e9817024fd575d71c0b61ca172711185948a278aa2d6ce8e12643` |
| `adapters/qatservicev6_tmp.py` | `865888eefd9491233ff744933c57e63b15a0c696a56f45eba2621e198c8068da` |
| `adapters/qatservicev6_activation_site/sitecustomize.py` | `f5a2d65dddd5c85a5e9fa4a401387298e43ccc0fbf71259dad425aba33cdc604` |
| `orchestration/qatservicev6_eval_parent_support_v1.py` | `2797fd8df8f06404988b8c8204414cbd08e39b261a0a8f5cabf6da105f53d7ae` |
| `orchestration/qatservicev6_promote.py` | `f747e849f9e078872723ec000a042e4874e5465e8af635bb64c37eaa043bd0fb` |
| `orchestration/qatservicev6_telemetry.py` | `07662640545b29fbd5634932f1cac96897cd4187132fad44341198965a398408` |
| `configs/qatservicev6_eval_parent_support_plan_v1.json` | `3201c4e3a13d4b77d53d73c71e11b44cdd9974e810937a1d17afbcdc1f8adf43` |
| `experiments/QATSERVICEV6/manifest.json` | `59d9c037c99d6f630d977e87101d7cbd373ff8e1431c3b09f0bfe83b5696e771` |
| `tests/test_qatservicev6_eval_v1.py` | `f1dd04c21d4e4ed28edcbf853dc7830105e82a431cd90ab674051e2e3cbcfb65` |
| `tests/test_qatservicev6_witness_binding_v1.py` | `43cbcc165d485a1d4b0dc3a2f248b7f24bb7d15e3ed6a51a291873ba8a661bc2` |
