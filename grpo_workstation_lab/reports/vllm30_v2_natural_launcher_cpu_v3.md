# V3 launcher alignment for the frozen V2 natural-call probe

**CPU-only result, 2026-09-29:** The new launcher `adapters/vllm30_v2_natural_resident_launcher_v3.py` targets the already frozen `VLLM30V2NATURAL0` artifact root and `grpo-lab-vllm30v2natural0.service`. It selects the existing V2 resident overlay and staged capture worker. No service, GPU, Docker environment, port, or external job was started. Previous launchers, hooks, staged sources, configs, manifests, and existing experiment artifacts were not changed.

| New file | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_natural_resident_launcher_v3.py` | `23ee6d5a70e8277936f971e9b5391272f807a1eeb8e0f07e08d3c2ab3f3695b8` |
| `tests/test_vllm30_v2_natural_launcher_v3.py` | `d869035304be33c85218a4d984196e5aa8a99e1d0d2a20c548f3498be33828f2` |

The read-only inspection found `experiments/VLLM30V2NATURAL0/` already owned by `kd` at mode `0700`, with a mode-`0600` `model_full_hash_preflight.json`. Its SHA256 is `ddc360869adfab1a5fb06189bbf572dcf89a7de63cacb88eaf409e4b04558115`. The preflight records the actual full local safetensors SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`, device `66308`, inode `64768465`, size `23265352448`, and mtime_ns `1780676363000000000`. The V3 launcher pins that preflight file and compares those fields with the current local file before producing a launch plan. It performs no 23-GB rehash.

The V3 command retains the archived PP3 Gemma4 QAT server flags and the new V2 resident source pins: staged worker `6e18ede854b74236c02b1fff3c829f9a80e2b4b5fd566fc95a60b6ab67db4377`, resident hook `f307363e0bb4e8898f5bbf6a30e8a93fe1a0f35d0d53b3865a1098514c4e5164`, activation overlay `6d7fcb6fa3d61697d0f80c5fc7ebf9c240d466a3f9f70c9a446a1fe76dc99e25`, and the unchanged native terminal `da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81`. The configured total model length is 65,536; this is **not** target-length execution proof. The launcher uses physical GPUs 0/1/5, local port 8023, and private output directories under the experiment root only when executed by the parent-owned lease.

`--execute` requires a nonempty `INVOCATION_ID` and an **exact** `grpo-lab-vllm30v2natural0.service` path component in `/proc/self/cgroup`; a prefix/suffix lookalike fails. It also checks that the existing experiment root is owned by the process and mode `0700`, and that the full-hash preflight is owned and mode `0600`. It creates only experiment-local directories/`server_config.json` after these checks. The parent must use the matching frozen service unit/monitor and reconcile leases before any live execution.

Executed from the project root:

```text
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_natural_launcher_v3.py -v
# 5 tests OK
timeout 120s python3 grpo_workstation_lab/adapters/vllm30_v2_natural_resident_launcher_v3.py --dry-run
# exit 0; prints the exact, unlaunched plan
```

Tests verify exact experiment/unit ID and V2 paths, full preflight file/weight identity, exact cgroup matching, private root mode, pinned source drift rejection, and `--execute` failure before any write both without an invocation ID and with an unowned invocation ID. A dry-run preserves the experiment directory listing, preflight digest, and the unrelated `benchmarks/results/gemma-4-31b-it-qat-w4a16-ct/server_config.json` digest. The test uses temporary private files for bad-mode simulation; it does not modify the existing experiment. Live PP3 startup, resident receipts, request capture, and numerical parity remain unverified.
