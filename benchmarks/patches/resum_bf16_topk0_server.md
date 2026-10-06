# Isolated BF16 #129 recollection with top-k disabled

This is a fresh base-policy collection for #129 `rich_4079`, seeds 42–45.
The old `training_collection_rich_4079` evidence and all QAT source remain
unchanged. The only server argv difference from its frozen vLLM 0.30.0 profile
is `--override-generation-config '{"top_k":0}'`. vLLM merges this field with
the model's generation config, retaining its other defaults. The earlier
candidate `--generation-config vllm` would replace those defaults and is not
used here. No `run_one.py` or `resum_collect.py` edit is needed.

The plan's isolated output root is
`benchmarks/results/resum/training_collection_rich_4079_topk0_v1`. Its
`base-rich-4079/server_config.json` is the exact config to pass to the
collector. `launch_manifest.json` freezes the parent server config digest,
source digests, generation config digest, vLLM version, and new config digest.
The collector writes its separate `collection_manifest.json` on collection;
that manifest also binds the BF16 checkpoint digest and four run paths.

From the repository root, rerun the CPU plan to verify the frozen files:

```sh
benchmarks/.venv/bin/python benchmarks/patches/resum_bf16_topk0_server.py plan
```

When GPUs 0,1,5 are free, launch the server in a dedicated terminal. The
launcher checks their current RTX 5090 bus mapping, compute-process occupancy,
port 8020, source digests, and vLLM version before executing the recorded argv.
It writes `server_invocation.json` once, so an attempted relaunch needs a new
output root instead of silently replacing provenance.

```sh
benchmarks/.venv/bin/python benchmarks/patches/resum_bf16_topk0_server.py launch \
  > benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079/server.log 2>&1
```

After `/v1/models` reports `gemma-4-31b-it`, run the existing collector in
another terminal:

```sh
benchmarks/agent-env/bin/python benchmarks/resum_collect.py collect \
  --batch base-rich-4079 \
  --output-root benchmarks/results/resum/training_collection_rich_4079_topk0_v1 \
  --base-url http://127.0.0.1:8020/v1 \
  --server-config benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079/server_config.json
```

Then prepare only after all four jobs finish and the server config hash in
each result matches the new collection manifest:

```sh
benchmarks/agent-env/bin/python benchmarks/resum_collect.py prepare \
  --batch base-rich-4079 \
  --output-root benchmarks/results/resum/training_collection_rich_4079_topk0_v1 \
  --server-config benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079/server_config.json \
  --output benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079/prepared_rollouts.json
```

The server default establishes top-k 0 for agent and summary calls, but the
existing request telemetry does not explicitly record inherited server
defaults. Check vLLM's resolved generation config and sampled responses
before treating these rollouts as exact-ratio training input. Earlier base
groups still used top-k 64 and must not be mixed into that input.
