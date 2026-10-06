# OpenScience native fake-model v6: ambiguous launch repair

**Status:** frozen CPU candidate for independent review. No Docker container, native CLI, GPU, model, task, verifier, service, or lease was launched for v6. Frozen v3/v4/v5 files were not edited.

The [v5 independent prelaunch review](openscience_native_fake_v5_independent_prelaunch_review.md) found an early launch leak: `docker run` can create a named container and then time out, return nonzero, or return a malformed ID. V5 held no cleanup identity until after a valid returned ID. V6 generates a unique `openscience-native-v6-<pid>-<UUID-prefix>` name and full UUID invocation marker; it fsyncs both an initial `receipt.json` and `container_attempt.json` **before** `docker run`. Docker gets the exact name and a matching `openscience.workstation.invocation` label.

On every attempted launch, including timeout or malformed output, v6 inspects only that exact name. It accepts ownership only if Docker reports the expected name, invocation label, 64-hex ID, pinned image, and all strict v5 configured/live mount, network, capability, CPU/RAM/swap/PID and environment checks. It then removes only the proved exact ID. If ownership is unclear, the daemon is unavailable, removal fails, or the name is absent after an ambiguous launch, `receipt.json` durably records `unresolved_container` with name and marker; the parent must reconcile the name before releasing its Docker lease. An absent name after a formerly confirmed launch is recorded as absent, not as a silently removed container. Cleanup never removes an unrelated name or unproved ID.

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v6 -v` passed **6/6**. The tests inject timeout, nonzero and malformed-ID outcomes after simulated daemon creation; all three recover the exact owned ID and remove it before bridge/CLI. A wrong invocation marker remains unresolved and is never removed. A name absent after ambiguous launch also remains unresolved. Existing strict inspect fault cases, source snapshot verification, and the inert absolute-path no-`--execute` guard pass. `py_compile` passed. These are CPU mocks; Docker behavior and native CLI behavior remain unmeasured for v6.

| Artifact | SHA256 |
| --- | --- |
| `tests/native_cli_fake_v6.py` | `a3aead8d40efaadc61762a84c25502ba62778cfe4db49b8bb8ea1b90926b3cb5` |
| `tests/test_native_cli_fake_v6.py` | `d520845e374fadd53a8cf4c78248c4f508d9c42fb9257041bfcb0bd625aeda45` |
| `configs/openscience_native_fake_v6_proposal.json` | `750eb435ab17286e92d1a4bfc5caaf234aa1692ebaeb4d0222537b49a58a5937` |
| Imported v3 relay / v1 config adapter | `d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266` / `404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805` |
| Native binary / sandbox image ID | `892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab` / `sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a` |

The [v6 proposal](../configs/openscience_native_fake_v6_proposal.json) uses an absolute `.py` entry script and a **sibling** lease artifact directory `OPENSCIENCENATIVEFAKEV6_LEASE`, leaving the diagnostic output directory create-only. It proposes no GPU, four host CPU threads, 12 GiB host RAM, one Docker slot, an externally capped 120-second process, 135-second unit plus 10-second stop, and a 155-second terminal lease reservation. Its direct command is:

```sh
/usr/bin/timeout -k 5s 120s /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/tests/native_cli_fake_v6.py \
  --execute --output-dir /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/experiments/OPENSCIENCENATIVEFAKEV6
```

The parent must independently pin script/proposal/lease-manifest digests and import hashes at admission, acquire the shared CPU/RAM/Docker lease, and reconcile exact container name/marker/ID after terminal exit. A `status=pass` receipt is only a fake-provider native tool/config lifecycle result; it cannot qualify a real SRE task, live model, long context, or solve rate. A `unresolved_container` receipt is a hard stop for automated lease release until parent live inspection resolves it.
