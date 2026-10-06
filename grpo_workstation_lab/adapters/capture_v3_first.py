"""Capture one prospective v3 #5 FIRST zero-adapter chat action.

Requires a live held clean reset and an already running vLLM service. Freezes
exact /tokenize IDs and provenance before submitting one chat completion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from capture_v2_actions import (
    DEFAULT_MANIFEST, MANIFEST_SHA256, chat_request, digest, parse_response,
    post, snapshot, validate_manifest, validate_server,
)
from capture_v2_tokenize import endpoint_for, save, save_json
from server_worker_identity import compare


CASE_ID = "APV2-F14301-FIRST"
SEED = 202609281751
ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "grpo_workstation_lab/configs/action_parity_contract_v3.json"
CONTRACT_SHA256 = "1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3"
LEASE_STATE = ROOT / "grpo_workstation_lab/orchestration/state.json"
OBSERVER_PYTHON = Path("/home/kd/anaconda3/bin/python")


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_holder_lease(state: dict, unit: str, pid: int, artifact_root: Path) -> dict:
    rows_by_table = []
    for table in ("leases", "active_lab_jobs"):
        rows = [row for row in state.get(table, []) if row.get("unit") == unit]
        _require(len(rows) == 1 and rows[0].get("docker_slots") == 1 and
                 rows[0].get("main_pid_at_launch") == str(pid) and
                 Path(rows[0].get("artifact_root", "")).resolve() == artifact_root.resolve(),
                 f"holder has no matching external Docker lease in {table}")
        rows_by_table.append(rows[0])
    _require(rows_by_table[0] == rows_by_table[1], "holder lease and active job differ")
    return rows_by_table[0]


def validate_pre_action_manifest(manifest: dict, reset: dict, request: dict) -> None:
    contract = json.loads(CONTRACT.read_text())
    required = contract["observed_clean_reset_gate"]["receipt_fields"]
    _require(all(field in manifest and manifest[field] is not None for field in required),
             "pre-action manifest lacks exact v3 reset field names")
    for field in ("task_number", "instance_id", "fixed_seed", "snapshot_sha256",
                  "workspace_path", "workspace_git_head", "container_id", "image_id",
                  "docker_argv", "setup_log_sha256", "setup_exit_status", "policy_version",
                  "started_utc"):
        _require(manifest[field] == reset[field], f"pre-action {field} differs from reset")
    for field, key in (("first_request_messages_sha256", "messages"),
                       ("first_request_tools_sha256", "tools")):
        expected = digest(json.dumps(request[key], sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode())
        _require(manifest[field] == expected, f"pre-action {field} differs")


REQUEST_CONTROL_KEYS = frozenset({"api_base", "drop_params", "timeout", "max_tokens",
                                  "temperature", "top_p", "seed", "logprobs",
                                  "top_logprobs", "extra_body", "parallel_tool_calls"})


def observed_controls(model_kwargs: dict) -> dict:
    _require(set(model_kwargs) == REQUEST_CONTROL_KEYS,
             "unexpected model request control names")
    _require(model_kwargs["extra_body"] == {
        "return_token_ids": True, "return_tokens_as_token_ids": True, "top_k": 0},
        "unexpected model extra_body controls")
    _require(type(model_kwargs["parallel_tool_calls"]) is bool and
             model_kwargs["parallel_tool_calls"] is True and
             model_kwargs["drop_params"] is True and
             model_kwargs["logprobs"] is True and
             model_kwargs["top_logprobs"] == 0 and
             type(model_kwargs["max_tokens"]) is int and
             type(model_kwargs["seed"]) is int and
             type(model_kwargs["temperature"]) in (int, float) and
             type(model_kwargs["top_p"]) in (int, float) and
             type(model_kwargs["timeout"]) is int and
             isinstance(model_kwargs["api_base"], str),
             "observed model controls have unexpected values or types")
    return {key: model_kwargs[key] for key in sorted(REQUEST_CONTROL_KEYS)}


def validate_actor_request(observed: dict, request: dict, tokenize_request: dict,
                           base_url: str) -> None:
    controls = observed_controls(observed["model_kwargs"])
    _require(observed["model_name"] == "hosted_vllm/" + request["model"] and
             controls["api_base"] == base_url and
             controls["max_tokens"] == request["max_tokens"] and
             controls["temperature"] == request["temperature"] and
             controls["top_p"] == request["top_p"] and
             controls["seed"] == request["seed"] and
             controls["extra_body"]["top_k"] == request["top_k"] and
             controls["extra_body"]["return_token_ids"] == request["return_token_ids"] and
             controls["extra_body"]["return_tokens_as_token_ids"] ==
             request["return_tokens_as_token_ids"] and
             controls["parallel_tool_calls"] == request["parallel_tool_calls"] and
             request["messages"] == tokenize_request["messages"] and
             request["tools"] == tokenize_request["tools"] and
             request["min_p"] == 0 and request["min_tokens"] == 0 and
             request["ignore_eos"] is False and request["logprobs"] is True and
             request["top_logprobs"] == 1 and request["include_reasoning"] is True and
             request["skip_special_tokens"] is False and
             request["add_generation_prompt"] is True and
             request["chat_template_kwargs"] is None,
             "chat request differs from observed actor policy or approved raw-score transform")


def dry_observe_first(reset_path: Path, output_path: Path, base_url: str) -> None:
    """Enter the real DefaultAgent's first query, intercept before LiteLLM HTTP."""
    mini_src = ROOT / "benchmarks/vendor/mini-swe-agent/src"
    empty_config = output_path.parent / "empty_mini_config"
    empty_config.mkdir(exist_ok=False)
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(empty_config)
    sys.path.insert(0, str(mini_src))
    spec = importlib.util.spec_from_file_location("apv3_observed_runner", ROOT / "benchmarks/run_one.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
    from minisweagent.models import get_model
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL

    reset = json.loads(reset_path.read_text())
    task = runner.load_task("fastapi_14301")
    config = get_config_from_spec(mini_src / "minisweagent/config/benchmarks/swebench.yaml")
    for key in ("system_template", "instance_template"):
        config["agent"][key] = config["agent"][key].replace("/testbed", "/workspace")
    config["agent"].update(step_limit=0, cost_limit=0.0, wall_time_limit_seconds=0,
                           output_path=None)
    config["model"].update(
        model_name="hosted_vllm/gemma-4-31b-it-qat-w4a16-ct", cost_tracking="ignore_errors",
        model_kwargs=config["model"].get("model_kwargs", {}) | {
            "api_base": base_url, "drop_params": True,
            "timeout": 86400, "max_tokens": 1024, "temperature": 1,
            "top_p": 1, "seed": SEED, "logprobs": True, "top_logprobs": 0,
            "extra_body": {"return_token_ids": True, "return_tokens_as_token_ids": True,
                           "top_k": 0}})
    model = get_model(config=config["model"])
    # Attach to the held container. DockerEnvironment.__init__ starts a new
    # container, so it must never run in this observer.
    environment = object.__new__(DockerEnvironment)
    environment.config = DockerEnvironmentConfig(
        image=runner.IMAGE, cwd="/workspace", run_args=reset["docker_arguments"],
        timeout=86400, container_timeout="1800", interpreter=["bash", "-c"])
    # First-query rendering uses the Docker config, never the container handle.
    # Keep the borrowed object unable to stop the holder even before finally.
    environment.container_id = None
    environment.logger = logging.getLogger("apv3.held_environment")
    captured = {}

    class FirstQueryObserved(BaseException):
        pass

    def intercept(raw_messages, **kwargs):
        prepared_messages = model._prepare_messages_for_api(raw_messages)
        captured.update({"schema_version": 1, "status": "first_query_intercepted_before_http",
                         "case_id": CASE_ID, "seed": SEED,
                         "reset_receipt_sha256": sha(reset_path),
                         "container_id": reset["container_id"],
                         "post_bootstrap_head": reset["workspace_git_head"],
                         "raw_agent_messages": raw_messages,
                         "messages": prepared_messages, "tools": [BASH_TOOL],
                         "model_name": model.config.model_name,
                         "model_kwargs": observed_controls(model.config.model_kwargs | kwargs),
                         "runner_sha256": sha(ROOT / "benchmarks/run_one.py"),
                         "swebench_config_sha256": sha(mini_src / "minisweagent/config/benchmarks/swebench.yaml"),
                         "litellm_model_sha256": sha(mini_src / "minisweagent/models/litellm_model.py")})
        raise FirstQueryObserved

    model.query = intercept
    try:
        agent = get_agent(model, environment, config["agent"], default_type="default")
        prompt = task["problem_statement"]
        if task.get("hints_text", "").strip():
            prompt += "\n\nHints:\n" + task["hints_text"].strip()
        try:
            agent.run(prompt)
        except FirstQueryObserved:
            pass
        else:
            raise RuntimeError("DefaultAgent did not reach an intercepted first model query")
    finally:
        # DockerEnvironment.__del__ calls cleanup(), which removes container_id.
        # This borrowed object must never own the held container on any exit path.
        environment.container_id = None
    _require(agent.n_calls == 1 and len(agent.messages) == 2 and
             captured.get("messages") and captured.get("tools") and
             not (output_path.parent / "observed_agent_trajectory.json").exists(),
             "dry query performed an action or saved a later trajectory")
    save_json(output_path, captured)


def observe_first(reset_path: Path, output_path: Path, base_url: str,
                  reset: dict) -> dict:
    command = [str(OBSERVER_PYTHON), str(Path(__file__)), "--dry-observe-first",
               "--reset-receipt", str(reset_path), "--output", str(output_path),
               "--base-url", base_url]
    subprocess.run(command, check=True, timeout=90)
    result = json.loads(output_path.read_text())
    _require(result.get("status") == "first_query_intercepted_before_http" and
             result.get("reset_receipt_sha256") == sha(reset_path) and
             result.get("case_id") == CASE_ID and result.get("seed") == SEED and
             result.get("container_id") == reset["container_id"] and
             result.get("post_bootstrap_head") == reset["workspace_git_head"] and
             result.get("model_name") == "hosted_vllm/gemma-4-31b-it-qat-w4a16-ct" and
             isinstance(result.get("messages"), list) and result["messages"] and
             isinstance(result.get("tools"), list) and result["tools"],
             "observed first agent query is missing or mismatched")
    controls = observed_controls(result.get("model_kwargs", {}))
    _require(controls["api_base"] == base_url and
             controls["seed"] == SEED and controls["max_tokens"] == 1024 and
             controls["temperature"] == 1 and controls["top_p"] == 1,
             "observed first agent request controls differ")
    for key, source in (("runner_sha256", ROOT / "benchmarks/run_one.py"),
                        ("swebench_config_sha256", ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/config/benchmarks/swebench.yaml"),
                        ("litellm_model_sha256", ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/litellm_model.py")):
        _require(result.get(key) == sha(source), f"observed agent source changed: {key}")
    return result


def validate_reset(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    receipt = json.loads(raw)
    _require(sha(CONTRACT) == CONTRACT_SHA256 and
             receipt.get("contract_sha256") == CONTRACT_SHA256 and
             receipt.get("status") == "clean_reset_observed" and
             receipt.get("provenance_stage") == "preliminary_reset_before_first_request" and
             receipt.get("lifecycle_mode") == "held_scheduler" and
             receipt.get("external_lease_verification") == "pending" and
             receipt.get("case_id") == CASE_ID and receipt.get("seed") == SEED and
             receipt.get("fixed_seed") == SEED and
             receipt.get("task_number") == 5 and
             receipt.get("instance_id") == "fastapi_14301" and
             receipt.get("policy_condition") == "zero_adapter" and
             receipt.get("adapter_sha256") is None and
             receipt.get("actor_call_count") == 0 and
             receipt.get("setup_status") == "completed" and
             receipt.get("setup_exit_status") == 0 and
             isinstance(receipt.get("bootstrap_command_returncodes"), list) and
             bool(receipt["bootstrap_command_returncodes"]) and
             all(code == 0 for code in receipt["bootstrap_command_returncodes"]) and
             receipt.get("container_ttl_seconds") == 1800 and
             receipt.get("holder_max_seconds") == 1700 and
             isinstance(receipt.get("policy_version"), str) and
             bool(receipt["policy_version"].strip()),
             "held v3 clean-reset receipt is absent or mismatched")
    sources = receipt.get("source_sha256") or {}
    _require(sources.get("grpo_workstation_lab/configs/action_parity_contract_v3.json") ==
             CONTRACT_SHA256 and
             receipt.get("container_id") == receipt["docker"]["container_id"] and
             receipt.get("image_id") == receipt["docker"]["image_id"] and
             isinstance(receipt.get("docker_argv"), list) and
             receipt["docker_argv"][-3:] == [receipt["docker"]["image_tag"],
                                          "sleep", "1800"] and
             receipt.get("snapshot_sha256") == sha(ROOT / "data/snapshots/fastapi_14301.tgz") and
             receipt.get("setup_log_sha256") == sha(Path(receipt["setup_log_path"])) and
             isinstance(receipt.get("snapshot_git_head"), str) and
             isinstance(receipt.get("workspace_git_head"), str) and
             receipt.get("container_git_head") == receipt["workspace_git_head"] and
             Path(receipt["workspace_path"]).resolve() ==
             (path.parent / "workspace").resolve(),
             "reset source, snapshot, setup, or workspace differs")
    _require(not (path.parent / "hold_outcome.json").exists(),
             "holder already exited")
    return receipt, digest(raw)


def holder_identity(reset: dict, receipt_path: Path, unit: str) -> dict:
    _require(unit.endswith(".service") and "/" not in unit and ".." not in unit,
             "holder unit name invalid")
    result = subprocess.run(["systemctl", "--user", "show", unit,
                             "-p", "ActiveState", "-p", "MainPID", "-p", "ControlGroup"],
                            check=True, capture_output=True, text=True, timeout=15)
    props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    pid = int(props.get("MainPID", "0"))
    _require(props.get("ActiveState") == "active" and pid > 0,
             "holder unit is not active")
    control_group = props.get("ControlGroup", "")
    _require(control_group.startswith("/") and control_group.endswith("/" + unit),
             "holder cgroup differs")
    state = json.loads(LEASE_STATE.read_text())
    lease = validate_holder_lease(state, unit, pid, receipt_path.parent.parent)
    proc = Path("/proc") / str(pid)
    argv = [piece.decode() for piece in (proc / "cmdline").read_bytes().split(b"\0") if piece]
    stat = (proc / "stat").read_text()
    ticks = int(stat.rsplit(") ", 1)[1].split()[19])
    cgroups = (proc / "cgroup").read_text().splitlines()
    _require(any(arg.endswith("observed_reset_receipt.py") for arg in argv) and
             "--hold" in argv and "--case-id" in argv and
             argv[argv.index("--case-id") + 1] == CASE_ID and
             "--seed" in argv and argv[argv.index("--seed") + 1] == str(SEED) and
             "--policy-condition" in argv and
             argv[argv.index("--policy-condition") + 1] == "zero_adapter" and
             "--policy-version" in argv and
             argv[argv.index("--policy-version") + 1] == reset["policy_version"] and
             "--output-dir" in argv and
             Path(argv[argv.index("--output-dir") + 1]).resolve() == receipt_path.parent.resolve() and
             ticks > 0 and f"0::{control_group}" in cgroups,
             "active holder command or cgroup differs from reset receipt")
    container_id = reset["docker"]["container_id"]
    result = subprocess.run(["docker", "inspect", container_id], check=True,
                            capture_output=True, text=True, timeout=15)
    rows = json.loads(result.stdout)
    _require(isinstance(rows, list) and len(rows) == 1, "container inspect differs")
    docker = rows[0]
    mounts = docker.get("Mounts") or []
    _require(docker.get("Id") == container_id and
             docker.get("Image") == reset["docker"]["image_id"] and
             docker.get("Created") == reset["docker"]["created_utc"] and
             docker.get("State", {}).get("Running") is True and
             type(docker.get("State", {}).get("Pid")) is int and
             docker["State"]["Pid"] > 0 and
             any(row.get("Destination") == "/workspace" and
                 Path(row.get("Source", "")).resolve() == Path(reset["workspace_path"]).resolve()
                 for row in mounts) and
             not (receipt_path.parent / "hold_outcome.json").exists(),
             "held container is absent, changed, or mounted elsewhere")
    host_head = subprocess.run(["git", "rev-parse", "HEAD"],
                               cwd=reset["workspace_path"], check=True,
                               capture_output=True, text=True, timeout=15).stdout.strip()
    container_head = subprocess.run(["docker", "exec", "-w", "/workspace",
                                     container_id, "git", "rev-parse", "HEAD"],
                                    check=True, capture_output=True, text=True,
                                    timeout=15).stdout.strip()
    _require(host_head == reset["workspace_git_head"] and
             container_head == host_head, "post-bootstrap baseline Git HEAD changed")
    return {"unit": unit, "pid": pid, "start_ticks": ticks,
            "control_group": control_group,
            "lease_id": lease["id"], "lease_started_utc": lease["started_utc"],
            "container_id": container_id, "image_id": reset["docker"]["image_id"],
            "docker_pid": docker["State"]["Pid"],
            "docker_started_at": docker["State"].get("StartedAt"),
            "workspace_path": reset["workspace_path"],
            "workspace_git_head": host_head}


def capture(args: argparse.Namespace) -> Path:
    _require(args.expected_workers > 0 and
             len(args.expected_gpu_uuid) == args.expected_workers and
             args.timeout > 0, "worker, UUID, and timeout arguments required")
    reset, reset_sha = validate_reset(args.reset_receipt)
    manifest_raw = args.manifest.read_bytes()
    _require(digest(manifest_raw) == MANIFEST_SHA256, "frozen task #5 input SHA differs")
    cases = validate_manifest(manifest_raw)
    case = cases[0]
    _require(case["case_id"] == CASE_ID and case["seed"] == SEED,
             "fixed FIRST case differs")
    source_hashes = json.loads(manifest_raw)["source_sha256"]
    config_raw = args.server_config.read_bytes()
    validate_server(config_raw, args.base_url, args.expected_workers)
    tokenize_url = endpoint_for(args.base_url)
    holder_before = holder_identity(reset, args.reset_receipt, args.holder_unit)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "command.json", {"argv": sys.argv, "started_utc": now(),
              "reset_receipt_sha256": reset_sha, "v3_contract_sha256": CONTRACT_SHA256,
              "frozen_first_manifest_sha256": digest(manifest_raw)})
    partial = {"status": "incomplete", "case_id": CASE_ID,
               "reset_receipt_sha256": reset_sha, "holder_before": holder_before}
    try:
        worker_before = snapshot("worker_before.json", args, directory)
        observed = observe_first(args.reset_receipt, directory / "observed_first_query.json",
                                 args.base_url, reset)
        _require(holder_identity(reset, args.reset_receipt, args.holder_unit) == holder_before,
                 "holder changed during first-query observation")
        tokenize_request = {"model": case["tokenize_request"]["model"],
                            "messages": observed["messages"], "tools": observed["tools"]}
        tokenize_body = json.dumps(tokenize_request, separators=(",", ":"),
                                   ensure_ascii=False).encode()
        save(directory / "tokenize.request.body", tokenize_body)
        status, raw = post(tokenize_url, tokenize_body, args.timeout)
        save(directory / "tokenize.response.body", raw)
        _require(status == 200, "live /tokenize did not return HTTP 200")
        tokenized = json.loads(raw)
        ids = tokenized.get("tokens")
        _require(isinstance(ids, list) and bool(ids) and
                 all(type(value) is int and value >= 0 for value in ids) and
                 tokenized.get("count") == len(ids) and
                 tokenized.get("max_model_len", 0) >= len(ids) + 1024,
                 "live /tokenize omitted exact first-query IDs or context headroom")
        holder_pre_action = holder_identity(reset, args.reset_receipt, args.holder_unit)
        _require(holder_pre_action == holder_before, "holder changed before action")
        observed_case = {**case, "tokenize_request": tokenize_request,
                         "prompt_token_ids": ids}
        request = chat_request(observed_case)
        request["parallel_tool_calls"] = True
        validate_actor_request(observed, request, tokenize_request, args.base_url)
        request_body = json.dumps(request, separators=(",", ":"), ensure_ascii=False).encode()
        input_manifest = {"schema_version": 1, "status": "frozen_before_own_sampling",
                          "case_id": CASE_ID, "task_number": 5,
                          "instance_id": "fastapi_14301", "seed": SEED,
                          "fixed_seed": SEED,
                          "policy_condition": "zero_adapter",
                          "policy_version": reset["policy_version"],
                          "adapter_sha256": None,
                          "actor_call_count_before": reset["actor_call_count"],
                          "v3_contract_sha256": CONTRACT_SHA256,
                          "v2_first_input_sha256": digest(manifest_raw),
                          "v2_candidate_request_matches_observed": tokenize_request == case["tokenize_request"],
                          "v2_candidate_ids_match_live": ids == case["prompt_token_ids"],
                          "reset_receipt_sha256": reset_sha,
                          "observed_first_query_sha256": digest((directory / "observed_first_query.json").read_bytes()),
                          "container_id": reset["container_id"],
                          "image_id": reset["image_id"],
                          "docker_argv": reset["docker_argv"],
                          "snapshot_sha256": reset["snapshot_sha256"],
                          "snapshot_git_head": reset["snapshot_git_head"],
                          "workspace_path": reset["workspace_path"],
                          "workspace_git_head": reset["workspace_git_head"],
                          "container_git_head": reset["container_git_head"],
                          "setup_log_sha256": reset["setup_log_sha256"],
                          "setup_exit_status": reset["setup_exit_status"],
                          "started_utc": reset["started_utc"],
                          "holder_identity": holder_pre_action,
                          "external_lease_verification": "holder_unit_and_container_live_before_action",
                          "serving_unit": args.unit,
                          "serving_gpu_uuids": args.expected_gpu_uuid,
                          "serving_worker_count": args.expected_workers,
                          "worker_before_sha256": digest((directory / "worker_before.json").read_bytes()),
                          "server_config_sha256": digest(config_raw),
                          "tokenize_request_sha256": digest(tokenize_body),
                          "tokenize_response_sha256": digest(raw),
                          "prompt_token_ids": ids,
                          "prompt_token_ids_sha256": digest(json.dumps(ids, separators=(",", ":")).encode()),
                          "messages": request["messages"], "tools": request["tools"],
                          "first_request_messages_sha256": digest(json.dumps(
                              request["messages"], sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False).encode()),
                          "first_request_tools_sha256": digest(json.dumps(
                              request["tools"], sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False).encode()),
                          "chat_template_settings": case["chat_template_settings"],
                          "sampling": case["sampling"], "output_limits": case["output_limits"],
                          "request_transform_from_actor": {
                              "top_logprobs": "0 to 1 for selected raw token scores",
                              "include_reasoning": True,
                              "skip_special_tokens": False,
                              "parallel_tool_calls": "explicitly preserved true"},
                          "source_sha256": {name: sha(ROOT / name) for name in source_hashes
                                            if name != "model.safetensors.archived_sha256"},
                          "model_safetensors_archived_sha256": source_hashes["model.safetensors.archived_sha256"],
                          "source_sha256_provenance": "current local sources hashed; model.safetensors digest is archived provenance only",
                          "capture_code_sha256": sha(Path(__file__)),
                          "reset_helper_code_sha256": sha(Path(__file__).with_name("observed_reset_receipt.py")),
                          "v2_capture_code_sha256": sha(Path(__file__).with_name("capture_v2_actions.py")),
                          "chat_request_sha256": digest(request_body),
                          "frozen_utc": now()}
        validate_pre_action_manifest(input_manifest, reset, request)
        save_json(directory / "input_manifest.json", input_manifest)
        input_sha = digest((directory / "input_manifest.json").read_bytes())
        print(input_sha, directory / "input_manifest.json", flush=True)
        # No model action request occurs before the durable manifest above.
        _require(digest(args.reset_receipt.read_bytes()) == reset_sha and
                 digest(args.manifest.read_bytes()) == digest(manifest_raw) and
                 digest(args.server_config.read_bytes()) == digest(config_raw),
                 "source changed before action")
        _require(holder_identity(reset, args.reset_receipt, args.holder_unit) == holder_pre_action,
                 "holder changed after input freeze")
        save(directory / "action.request.body", request_body)
        partial["input_manifest_sha256"] = input_sha
        status, raw_response = post(args.base_url + "/chat/completions", request_body,
                                    args.timeout)
        save(directory / "action.response.body", raw_response)
        _require(status == 200, "chat completion did not return HTTP 200")
        selected = parse_response(json.loads(raw_response), observed_case)
        worker_after = snapshot("worker_after.json", args, directory)
        stability = compare(worker_before, worker_after)
        holder_after = holder_identity(reset, args.reset_receipt, args.holder_unit)
        _require(holder_after == holder_before and
                 digest(args.reset_receipt.read_bytes()) == reset_sha and
                 digest(args.server_config.read_bytes()) == digest(config_raw),
                 "holder or source changed during action")
        result = {"schema_version": 1, "status": "captured", "case_id": CASE_ID,
                  "v3_contract_sha256": CONTRACT_SHA256,
                  "input_manifest_sha256": input_sha,
                  "reset_receipt_sha256": reset_sha,
                  "holder_before": holder_before, "holder_after": holder_after,
                  "worker_stability": stability,
                  "request_body_sha256": digest(request_body),
                  "response_body_sha256": digest(raw_response),
                  "http_status": status, "probability_basis": "raw_logprobs",
                  "sampling": case["sampling"], "action": selected,
                  "natural_action_token_count": len(selected["generated_token_ids"]),
                  "meets_v3_natural_16_token_coverage": len(selected["generated_token_ids"]) >= 16,
                  "captured_utc": now(), "qualified_for_optimizer": False}
        save_json(directory / "action_capture.json", result)
        return directory / "action_capture.json"
    except Exception as error:
        partial["status"] = "failed"
        partial["error_type"] = type(error).__name__
        partial["failed_utc"] = now()
        save_json(directory / "partial.json", partial)
        raise


def main() -> None:
    if sys.argv[1:2] == ["--dry-observe-first"]:
        observer = argparse.ArgumentParser(description="Intercept one held DefaultAgent first query before HTTP")
        observer.add_argument("--dry-observe-first", action="store_true")
        observer.add_argument("--reset-receipt", required=True, type=Path)
        observer.add_argument("--output", required=True, type=Path)
        observer.add_argument("--base-url", required=True)
        seen = observer.parse_args()
        dry_observe_first(seen.reset_receipt, seen.output, seen.base_url)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-receipt", type=Path, required=True)
    parser.add_argument("--holder-unit", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--unit", required=True, help="vLLM service unit")
    parser.add_argument("--expected-workers", type=int, required=True)
    parser.add_argument("--expected-gpu-uuid", action="append", required=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    path = capture(args)
    print(digest(path.read_bytes()), path)


if __name__ == "__main__":
    main()
