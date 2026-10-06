# vLLM 0.30 V2 capture overlay: CPU activation result

**Status:** CPU source/import proof passed. No GPU, Docker, vLLM service, model weight, installed site-package, or shared lab state was modified. This does **not** qualify a live capture, resident checkpoint, or training update.

## Exact files and pins

| File | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_activation_v1.py` | `fca8bf14409247ef8dba991f18331797f73918cec2781bc7de9ef0433977b48d` |
| `adapters/vllm30_v2_activation_site_v1/sitecustomize.py` | `e2eeaade8c8e39554b9a5c84f196a28eb188b2ed068dbc7d001ea346ff289e7e` |
| `tests/test_vllm30_v2_activation_v1.py` | `d19786beadeea3c414aa7b9a118b06a8d1b631254f022d088dfede68d4e94a16` |

The overlay pins installed vLLM distribution version `0.30.0`, the exact `benchmarks/.venv` Python prefix and installed package root, and two original files: V2 worker SHA `174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce`; terminal SHA `e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329`. It redirects only their exact module names to the staged worker SHA `8f5e60cdf1345932a8ec51f7288b6ae8a049f8e71fe9805375deedad8b1a950f` and terminal SHA `da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81`. Each load compiles verified source bytes instead of accepting an existing `.pyc`, rechecks source after module execution, then writes a create-only, fsynced per-PID import receipt with `module.__file__` and SHA. Activation also writes a receipt. A new boot ID permits `benchmarks/serve_model.py` to `execvpe` into the vLLM CLI under the same PID without receipt collision. Any opted-in activation or targeted import failure exits status 86 to prevent an uninstrumented fallback.

The bootstrap is opt-in only with `GRPO_LAB_V2_CAPTURE_ENABLE=1`; its directory must precede the installed vLLM path in `PYTHONPATH`, alongside the lab `adapters` directory. A path entry alone is insufficient because `vllm` is an installed regular package. `benchmarks/serve_model.py:169–190` copies environment to the vLLM CLI and uses `execvpe`. Installed `vllm/v1/engine/async_llm.py:51` and `llm_engine.py:34` import the shared terminal module; the GPU worker's V2 model runner import needs live worker verification.

## Executed CPU evidence

`timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_activation_v1.py -v` passed **7/7** in 17.354 seconds. A fresh `CUDA_VISIBLE_DEVICES=''` subprocess imported both installed vLLM module names and reported `module.__file__` at the exact two staged paths above, with matching SHA; its import directory had one activation and two module receipts from the same PID. Another subprocess without opt-in imported the original installed files and emitted no receipt. Missing import directory and an invalid opt-in value exited 86. Installed-version drift and both original-source and staged-source mutation were rejected. A subprocess `execv` restart under the same PID wrote two distinct activation receipts and then imported the staged terminal file. These tests do not start an engine or require CUDA.

## Concrete proposed bounded live command

After the parent independently reviews these exact bytes, reconciles leases and processes, and freezes a new manifest and monitor, its one-service candidate can use the following resolved program command. The import and capture directories must first be created mode 0700 under the fresh `VLLM30V2NATURAL0` experiment directory; this example port and GPU allocation are **proposed**, not reserved. The parent should place this command in `lease_run.py` with an exclusive GPU 0/1/5 lease, 900-second `RuntimeMaxSec`, zero swap, 2-GiB/card reserve, one port and no Docker slot for the initial natural call:

```sh
env PYTHONPATH=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/vllm30_v2_activation_site_v1:/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters GRPO_LAB_V2_CAPTURE_ENABLE=1 GRPO_LAB_V2_IMPORT_DIR=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/VLLM30V2NATURAL0/imports GRPO_LAB_CAPTURE_DIR=/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/VLLM30V2NATURAL0/capture /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/serve_model.py gemma-4-31b-it-qat-w4a16-ct --port 8023 --gpus 0,1,5 --parallel 3 --parallel-mode pp --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.75 --language-model-only --enable-lora --max-lora-rank 32 --raw-logprobs
```

The parent must hash-pin this activation code, bootstrap, staged modules, tap and wrapper in the new manifest because `lease_run.py` snapshots only the direct entry script and local imports. The monitor must bind actual API/engine and all three PP worker PIDs to the new systemd cgroup and require their activation receipts, the terminal module receipt in the engine process, and the worker module receipt in **each** PP worker. Ignore the wrapper's short-lived GPU-selection probe as a worker; it inherits `PYTHONPATH` and can write an activation-only receipt. Validate exact `module_file`, staged SHA, installed SHA, `boot_id`, PID, invocation ID, and that a first real request yields a worker token receipt plus native-terminal/HTTP join. A receipt from this CPU test is not evidence for the live process.

**Unverified:** startup under the real PP3 engine; whether all workers inherit this `PYTHONPATH`; selected-token capture cost; worker/API request-ID join; resident effective QAT weight bytes; nonzero-adapter serving agreement; complete K=6 episode/reward/update/resume; compaction; and the 32,768-input plus 32,768-output stress case. The staged tap itself requires separate independent review and may need repair before this live command is admissible.
