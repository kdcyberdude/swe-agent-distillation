# Prospective rich_3882 POSTTOOL and BOUNDARY input freeze

`freeze_v2_posttool_inputs.py` is CPU-only and does not call a model or execute bash. It cannot prepare real inputs yet: there are no saved first-actor and completed-tool receipts for task #6 (`rich_3882`) in this lab. A synthetic observation cannot satisfy the v2 selector. Capture both cases from separate clean resets **before** requesting either second actor response. The selected second call is the first call immediately following one completed bash observation. If the BOUNDARY call tokenizes below 1,025 IDs, the case fails; do not substitute a later or different call.

The parent-owned first actor/tool capture is one JSON file with `cases` in contract order (`APV2-R3882-POSTTOOL`, `APV2-R3882-BOUNDARY`). Each case must include:

- `case_id`, `task_number: 6`, `instance_id: "rich_3882"`, its contract `seed` (202609281752 or 202609281754), SHA256 of `data/snapshots/rich_3882.tgz`, a unique nonempty `task_reset_identifier`, `clean_reset: true`, `verifier_internals_exposed: false`, and `reference_solution_exposed: false`.
- `agent_messages_before_second_call`: the original four mini-swe-agent messages (system, user, assistant with its original bash `tool_calls` and `extra`, tool with original `tool_call_id`, `content`, and `extra`). Preserve the raw observation; the adapter verifies it against the executed output and production observation template.
- `first_actor_exchange`: `completed: true`, original `request_messages`, serialized raw HTTP `request_body` and `response_body`, `response_message`, and exact `generated_token_ids`. The raw request must contain the production model alias, original first-call messages, and production bash tool. The raw response must contain the same message and token IDs.
- `tool_execution`: the actual selected `tool_call_id`, `command`, `output`, integer `returncode`, `exception_info`, and `completed: true` from that execution. The call ID, command, output, return code, and rendered observation must match the history.
- `second_call_request_messages`: the exact request messages after mini-swe-agent strips `extra` from the four history messages; `second_call_tokenize_request`: `{"model": "gemma-4-31b-it-qat-w4a16-ct", "messages": [...], "tools": [production bash tool]}`. These are checked against the original history.

The capture must be from a clean reset of the selected snapshot and use the same task prompt, runner, chat template, and tool protocol as `benchmarks/run_one.py`. Save the command, Docker reset/container identity, first actor request/response, and actual shell execution transcript alongside this file. The adapter validates internal consistency and hashes the capture; it cannot independently prove a claimed execution happened. A parent reviewer must inspect the provenance and confirm the prompt contains no verifier internals or reference solution.

Then the parent runs:

```bash
/home/kd/anaconda3/bin/python grpo_workstation_lab/adapters/freeze_v2_posttool_inputs.py prepare --capture /absolute/path/to/real_actor_tool_capture.json
```

Save a loopback `/tokenize` receipt with the same shape as `APV2INPUTS`: `base_url`, `endpoint`, `captured_utc`, `model_source_sha256`, stable `server_identity_before` and `server_identity_after`, and two `exchanges` in contract order. Each exchange has case ID, POST URL, raw JSON request body matching the pending `tokenize_request`, HTTP 200, and raw response body with `tokens`, `count`, and `max_model_len`. This receipt must be captured before any second actor generation. Then run:

```bash
/home/kd/anaconda3/bin/python grpo_workstation_lab/adapters/freeze_v2_posttool_inputs.py finalize --capture /absolute/path/to/real_actor_tool_capture.json --tokenize-receipt /absolute/path/to/saved_tokenize_receipt.json
sha256sum grpo_workstation_lab/experiments/APV2POSTTOOLINPUTS/manifest.json grpo_workstation_lab/experiments/APV2POSTTOOLINPUTS/manifest.final.json
```

`finalize` retains the pending manifest, writes the final manifest exclusively, and records exact server prompt IDs and hashes. It rejects missing or changed receipts, unstable workers, invalid IDs/counts, inadequate model context, and a BOUNDARY prompt below 1,025 IDs. The final record remains `optimizer_or_generation_admission=false`; the frozen hash must be reviewed before second-call generation. The archived 22-GiB tensor SHA is carried as an archived identity claim, not a fresh tensor read. No v2 optimizer authorization follows from this freeze.

CPU test: `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_freeze_v2_posttool_inputs.py grpo_workstation_lab/tests/test_freeze_v2_case_inputs.py`.
