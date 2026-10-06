# Serving-policy identity gate

## Implemented path

`adapters/server_identity.py` provides read-only `capture` and `compare` commands. Capture hashes the local QAT `model.safetensors`, model/generation/tokenizer configuration and chat template; checks the archived `serve_model.py` argv, QAT path, served alias, loopback endpoint, 65,536-token context, `/v1/models` base root, and a live `/proc/<pid>` command line plus process start tick. It saves the full `/models` response and the file/engine/configuration evidence. For an updated policy, it additionally requires `--enable-lora`, `--max-lora-rank >=32`, a named `--lora-modules` path, rank 32 and alpha 64 in `adapter_config.json`, matching `training_state.json` policy version/tensor ID, and the adapter manifest's weights-file SHA256.

Capture before and after rollout. `compare` rejects any change in the process identity, server argv/configuration, source files, adapter files, alias, checkpoint, or `/models` response. It checks each rollout `result.json` and `training_calls.jsonl` against that identity, including temperature 1, top-p 1, and captured top-k 0. It returns `configuration_matched`, `loaded_bytes_verified=false`, and `learner_server_parity_verified=false`; it is not an approval for a GRPO update.

Example, after a parent-authorized server is running (the PID and source SHA must be measured, not guessed):

```sh
python grpo_workstation_lab/adapters/server_identity.py capture \
  --server-config grpo_workstation_lab/experiments/Q0S/server_config.json \
  --base-url http://127.0.0.1:8021/v1 --pid <server-pid> \
  --source-sha256 1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20 \
  --policy-version base --output grpo_workstation_lab/experiments/Q0S/identity_before.json
```

For a rank-32 updated adapter, also pass `--adapter-alias <alias> --adapter-sha256 <tensor-sha256> --policy-version <version>`, capture after collection into a different output file, then compare with `--before`, `--after`, and one `--run-dir` per attempt. Output files are refused if they already exist. The adapter hash is the tensor checksum from `resum_training.save_adapter`; the file SHA256 is separately checked against `adapter_manifest.json`.

## Evidence and integration

- `benchmarks/serve_model.py:97-120,169-185` constructs the vLLM `serve` argv and writes `server_config.json` immediately before `os.execvpe`; this is a startup configuration declaration.
- `benchmarks/resum_collect.py:183-220` already checks model path, LoRA alias/rank/manifest and `/v1/models` IDs; this lab gate adds on-disk source/template hashes, live process start identity, and before/after rollout comparison.
- `benchmarks/resum_training.py:521-558` defines the adapter tensor/file manifest and rank/alpha export configuration. `benchmarks/run_one.py:915-956` snapshots server configuration in each rollout; its per-call capture records policy and sampling fields.
- `grpo_workstation_lab/experiments/Q0S/server_config.json` records QAT path, vLLM 0.30.0, port 8021, PP3, context 65,536, and a rank-32 LoRA ceiling with no adapter loaded. `Q0S/models_response.json` lists the QAT base alias/root and context. The source SHA in `R0SMOKE/manifest.json` is `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`.
- `python -m unittest discover -s grpo_workstation_lab/tests -p test_server_identity.py -v`: 3 CPU tests passed. They exercise source/template/process capture, reject a false `/models` root, reject sampler drift and a changed process start identity, and reject changed adapter bytes. No GPU load, Docker run, or live service request was made for this implementation.

## Remaining exact-identity gap

An archived argv, on-disk file hashes, PID command line, and `/models` alias/root do not prove that the running vLLM engine actually loaded those bytes or that it has not retained an older LoRA in GPU memory. This gate is auditable configuration evidence. Exact loaded-policy identity still requires a startup/load attestation tied to the serving process or selected-token parity against the independently loaded learner for the same exact prompt and adapter, both before and after synchronization. Raw-policy log-probability semantics and nonzero-adapter parity remain separate numerical gates. A matching capture alone must not be promoted to `loaded_bytes_verified=true`.
