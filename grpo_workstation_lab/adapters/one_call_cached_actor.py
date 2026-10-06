"""Run one fresh #5 FIRST mini-swe-agent step against the cached localhost bridge.

The parent owns the held reset, Docker lease, and six-GPU server lease. This
actor borrows the held container; it never creates or removes one. No retry or
second model query is allowed. All artifacts are exclusive and fail closed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import subprocess
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import capture_v3_first as v3
from capture_v2_actions import post, save, save_json

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
FIRST = LAB / "experiments/APV3FIRST5090ZERO0/capture/input_manifest.json"
FIRST_SHA256 = "51167e8f532a263a377768184b10f5d40c5db3474c56981ed0eb26ad251e444a"
SERVER_MANIFEST = LAB / "experiments/SAMEENGCACHESERVE0/manifest.json"
BRIDGE_ID = "SAMEENGCACHESERVE0"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MINI = ROOT / "benchmarks/vendor/mini-swe-agent/src"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def response_rows(response: dict, prompt_ids: list[int]) -> dict:
    require(response.get("model") == MODEL and response.get("prompt_token_ids") == prompt_ids,
            "response model or prompt IDs differ")
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, "response choice count differs")
    choice = choices[0]
    ids = choice.get("token_ids")
    content = (choice.get("logprobs") or {}).get("content")
    samples = response.get("sampling_selected_logprobs")
    require(choice.get("finish_reason") == "tool_calls" and isinstance(ids, list) and
            1 <= len(ids) <= 256 and all(type(i) is int and i >= 0 for i in ids) and
            isinstance(content, list) and len(content) == len(ids) and
            isinstance(samples, list) and len(samples) == len(ids),
            "complete response token or score arrays missing")
    import math
    raw = []
    for token, row in zip(ids, content):
        score = row.get("logprob") if isinstance(row, dict) else None
        require(isinstance(row, dict) and row.get("token") == f"token_id:{token}" and
                type(score) in (float, int) and math.isfinite(score),
                "raw selected score does not align with token ID")
        raw.append(score)
    require(all(type(score) in (float, int) and math.isfinite(score) for score in samples) and
            response.get("usage", {}).get("prompt_tokens") == len(prompt_ids) and
            response.get("usage", {}).get("completion_tokens") == len(ids),
            "sampling scores or usage differ")
    return {"prompt_token_ids": prompt_ids, "generated_token_ids": ids,
            "selected_raw_model_logprobs": raw,
            "selected_sampling_distribution_logprobs": samples,
            "finish_reason": choice["finish_reason"]}


def link_actor_result(result: dict, response: dict, rows: dict) -> dict:
    """Bind the LiteLLM parser and executed bash action to the raw bridge body."""
    parser = result.get("parser") or {}
    tool = result.get("tool_result") or {}
    parsed = parser.get("response") or {}
    require(result.get("n_calls") == 1 and parser.get("status") == "parsed" and
            tool.get("status") == "executed", "one actor call/parser/tool receipt missing")
    require(all(parsed.get(key) == response.get(key)
                for key in ("id", "created", "model", "object", "prompt_token_ids",
                            "sampling_selected_logprobs")),
            "LiteLLM response identity or sampled scores differ from raw bridge body")
    require(all((parsed.get("usage") or {}).get(key) ==
                (response.get("usage") or {}).get(key)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")),
            "LiteLLM usage differs from raw bridge body")
    pchoices, rchoices = parsed.get("choices"), response.get("choices")
    require(isinstance(pchoices, list) and len(pchoices) == 1 and
            isinstance(rchoices, list) and len(rchoices) == 1,
            "LiteLLM or raw choice missing")
    pchoice, rchoice = pchoices[0], rchoices[0]
    require(all(pchoice.get(key) == rchoice.get(key)
                for key in ("index", "finish_reason", "logprobs")) and
            (pchoice.get("provider_specific_fields") or {}).get("token_ids") ==
            rows["generated_token_ids"],
            "LiteLLM token IDs or raw selected scores differ from bridge body")
    pmessage, rmessage = pchoice.get("message") or {}, rchoice.get("message") or {}
    require(pmessage.get("role") == rmessage.get("role") and
            pmessage.get("content") == rmessage.get("content") and
            pmessage.get("reasoning_content") == rmessage.get("reasoning") and
            pmessage.get("tool_calls") == rmessage.get("tool_calls"),
            "LiteLLM parsed message or tool call differs from bridge body")
    calls = rmessage.get("tool_calls")
    require(isinstance(calls, list) and len(calls) == 1 and
            calls[0].get("type") == "function" and
            calls[0].get("function", {}).get("name") == "bash" and
            isinstance(calls[0].get("id"), str) and calls[0]["id"],
            "one identified bash tool call required")
    command = json.loads(calls[0]["function"]["arguments"])
    actions = parser.get("actions")
    require(isinstance(command, dict) and set(command) == {"command"} and
            isinstance(command["command"], str) and command["command"] and
            isinstance(actions, list) and len(actions) == 1 and
            actions[0].get("command") == command["command"] and
            actions[0].get("tool_call_id") == calls[0]["id"] and
            tool.get("executed_action") == actions[0],
            "executed bash action differs from raw bridge tool call")
    return {"response_id": response["id"], "tool_call_id": calls[0]["id"],
            "command_sha256": sha(command["command"].encode())}


def valid_base_url(base: str) -> None:
    parsed = urlsplit(base)
    require(parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost") and
            parsed.port == 8023 and parsed.path == "/v1" and not parsed.query and
            not parsed.fragment and not parsed.username and not parsed.password,
            "only the cached localhost bridge on port 8023 is supported")


def rank_zero_pid(workers: list[dict]) -> int:
    require(sorted(row.get("local_rank") for row in workers) == list(range(6)),
            "bridge local ranks missing or duplicated")
    return next(row["pid"] for row in workers if row["local_rank"] == 0)


def bridge_unit(manifest: dict) -> str:
    bridge_id = manifest["id"]
    require(bridge_id in ("SAMEENGCACHESERVE0", "SAMEENGCACHESERVE1"),
            "unsupported cached bridge version")
    return f"grpo-lab-{bridge_id.lower()}.service"


def bridge_identity(capture_dir: Path, manifest: dict) -> dict:
    """Bind the loopback listener and six live rank processes to the reviewed lease."""
    expected = (Path(manifest["resource_request"]["artifact_root"]) / "capture").resolve()
    require(capture_dir.resolve() == expected, "bridge capture directory differs from manifest")
    bridge_id = manifest["id"]
    unit = bridge_unit(manifest)
    state = json.loads(v3.LEASE_STATE.read_text())
    rows = []
    for table in ("leases", "active_lab_jobs"):
        matches = [row for row in state.get(table, []) if row.get("id") == bridge_id]
        require(len(matches) == 1 and matches[0].get("unit") == unit and
                matches[0].get("artifact_root") == manifest["resource_request"]["artifact_root"] and
                matches[0].get("ports") == [8023] and
                matches[0].get("gpu_uuids") ==
                manifest["resource_request"]["gpu_uuids"] and
                matches[0].get("docker_slots") == 0 and
                not matches[0].get("ended_utc"),
                f"reviewed bridge lease absent in {table}")
        rows.append(matches[0])
    require(rows[0] == rows[1], "bridge lease and active job differ")
    show = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ActiveState",
                           "-p", "MainPID", "-p", "ControlGroup"], check=True,
                          capture_output=True, text=True, timeout=15)
    props = dict(line.split("=", 1) for line in show.stdout.splitlines() if "=" in line)
    cgroup = props.get("ControlGroup", "")
    require(props.get("ActiveState") == "active" and
            props.get("MainPID") == rows[0].get("main_pid_at_launch") and
            cgroup.startswith("/") and cgroup.endswith("/" + unit),
            "bridge unit identity differs")
    worker_path = capture_dir / "worker_identity.json"
    workers = json.loads(worker_path.read_text()).get("ranks")
    require(isinstance(workers, list) and len(workers) == 6 and
            sorted(row.get("physical_index") for row in workers) == list(range(6)),
            "six bridge workers missing")
    for row in workers:
        require(row.get("gpu_uuid") == manifest["resource_request"]["gpu_uuids"][row["physical_index"]],
                "bridge worker GPU UUID differs")
        pid = row.get("pid")
        require(type(pid) is int and pid > 0, "bridge worker PID missing")
        proc = Path("/proc") / str(pid)
        stat = (proc / "stat").read_text()
        ticks = int(stat.rsplit(") ", 1)[1].split()[19])
        require(ticks == row.get("process_start_ticks") and
                f"0::{cgroup}" in (proc / "cgroup").read_text().splitlines(),
                "bridge worker process or cgroup differs")
    listener = subprocess.run(["ss", "-H", "-ltnp", "sport = :8023"], check=True,
                              capture_output=True, text=True, timeout=15)
    listening = re.findall(r"pid=(\d+)", listener.stdout)
    rank0 = rank_zero_pid(workers)
    require(listening == [str(rank0)] and "127.0.0.1:8023" in listener.stdout,
            "port 8023 is not owned by the reviewed rank-zero bridge")
    return {"unit": unit, "main_pid": int(props["MainPID"]), "control_group": cgroup,
            "rank_zero_pid": rank0, "worker_identity_sha256": v3.sha(worker_path),
            "lease_started_utc": rows[0]["started_utc"]}


def reuse_tokenize(prior: Path, bridge_dir: Path, reset_sha: str, holder: dict,
                   bridge: dict, server_sha: str, first: dict,
                   reset_path: Path, holder_unit: str, base_url: str) -> tuple[bytes, bytes]:
    """Admit only ACTION1's pre-chat tokenize exchange on the same live actors."""
    require(prior.resolve() ==
            (LAB / "experiments/SAMEENGFIRSTACTION1/capture").resolve(),
            "only the reviewed ACTION1 tokenize receipt may be reused")
    failure = json.loads((prior / "failure.json").read_text())
    log = (prior.parent / "unit.log").read_text()
    require(failure.get("status") == "failed" and
            failure.get("stage") == "actor_call" and
            failure.get("error_type") == "FileExistsError" and
            "empty_mini_config" in failure.get("message", "") and
            "FileExistsError" in log and "actor_step" in log and
            "empty_mini_config" in log and
            "one_call_cached_actor.py" in log,
            "ACTION1 did not fail at the proven pre-chat config collision")
    absent = ("chat.request.body", "chat.response.body", "call_freeze.json",
              "generation_trace.json", "chat.trace.json", "rank_scores.json",
              "rank_comparison.json", "tool_attempt.json", "agent_trajectory.json",
              "actor_receipt.json")
    require(all(not (prior / name).exists() for name in absent) and
            all(not (bridge_dir / name).exists() for name in absent),
            "ACTION1 or bridge has a chat, generation, or tool attempt")
    command = json.loads((prior / "command.json").read_text())
    freeze = json.loads((prior / "input_freeze.json").read_text())
    observed_path = prior / "observed_first_query.json"
    observed = json.loads(observed_path.read_text())
    require(command.get("reset_receipt_sha256") == reset_sha and
            command.get("holder_before") == holder and
            command.get("bridge_before") == bridge and
            command.get("server_manifest_sha256") == server_sha and
            command.get("argv", [None])[command["argv"].index("--reset-receipt") + 1] ==
            str(reset_path) and
            command["argv"][command["argv"].index("--holder-unit") + 1] == holder_unit and
            command["argv"][command["argv"].index("--base-url") + 1] == base_url and
            Path(command["argv"][command["argv"].index("--bridge-capture-dir") + 1]).resolve() ==
            bridge_dir.resolve(),
            "ACTION1 command or live holder/bridge differs")
    prior_body = (prior / "tokenize.request.body").read_bytes()
    prior_raw = (prior / "tokenize.response.body").read_bytes()
    require(prior_body == (bridge_dir / "tokenize.request.body").read_bytes() and
            prior_raw == (bridge_dir / "tokenize.response.body").read_bytes(),
            "saved ACTION1 tokenize bytes differ from live bridge")
    tokenized = json.loads(prior_raw)
    request = json.loads(prior_body)
    require(request == {"model": MODEL, "messages": first["messages"],
                        "tools": first["tools"]} and
            tokenized.get("tokens") == first["prompt_token_ids"] and
            tokenized.get("count") == 1302 and
            tokenized.get("max_model_len", 0) >= 2326 and
            observed.get("messages") == first["messages"] and
            observed.get("tools") == first["tools"] and
            observed.get("reset_receipt_sha256") == reset_sha and
            freeze.get("status") == "frozen_before_own_sampling" and
            freeze.get("reset_receipt_sha256") == reset_sha and
            freeze.get("holder_identity") == holder and
            freeze.get("server_manifest_sha256") == server_sha and
            freeze.get("frozen_first_input_sha256") == FIRST_SHA256 and
            freeze.get("observed_first_query_sha256") == v3.sha(observed_path) and
            freeze.get("tokenize_request_sha256") == sha(prior_body) and
            freeze.get("tokenize_response_sha256") == sha(prior_raw) and
            freeze.get("prompt_token_ids") == first["prompt_token_ids"] and
            freeze.get("messages") == first["messages"] and
            freeze.get("tools") == first["tools"],
            "ACTION1 frozen input or token IDs differ")
    pre_action = json.loads((bridge_dir / "pre_action.json").read_text())
    require(pre_action.get("input_manifest_sha256") == FIRST_SHA256 and
            pre_action.get("server_manifest_sha256") == server_sha and
            pre_action.get("prompt_token_ids") == first["prompt_token_ids"] and
            pre_action.get("messages") == first["messages"] and
            pre_action.get("tools") == first["tools"],
            "live bridge pre-action identity differs")
    return prior_body, prior_raw


def acquire_tokenize(body: bytes, reused: tuple[bytes, bytes] | None,
                     base_url: str, timeout: int) -> bytes:
    if reused is not None:
        require(body == reused[0], "fresh observed tokenize request differs from ACTION1")
        return reused[1]
    status, raw = post(base_url.removesuffix("/v1") + "/tokenize", body, timeout)
    require(status == 200, "bridge tokenize failed")
    return raw


def run(args: argparse.Namespace) -> Path:
    valid_base_url(args.base_url)
    require(not args.output_dir.exists(), "actor output must be new")
    reset, reset_sha = v3.validate_reset(args.reset_receipt)
    holder = v3.holder_identity(reset, args.reset_receipt, args.holder_unit)
    require(sha(FIRST.read_bytes()) == FIRST_SHA256, "frozen first input changed")
    first = json.loads(FIRST.read_text())
    server_raw = SERVER_MANIFEST.read_bytes()
    server = json.loads(server_raw)
    require(server["id"] == BRIDGE_ID and
            server["frozen_first_input_sha256"] == FIRST_SHA256 and
            server["policy_condition"] == "zero_adapter" and
            server["maximum_generated_tokens"] == 256 and
            server["qualified_for_optimizer"] is False,
            "cached bridge manifest differs")
    bridge_before = bridge_identity(args.bridge_capture_dir, server)
    reused = None
    if args.reuse_tokenize_from is not None:
        reused = reuse_tokenize(args.reuse_tokenize_from, args.bridge_capture_dir,
                                reset_sha, holder, bridge_before, sha(server_raw),
                                first, args.reset_receipt, args.holder_unit,
                                args.base_url)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_json(args.output_dir / "command.json", {"argv": sys.argv,
              "reset_receipt_sha256": reset_sha, "holder_before": holder,
              "server_manifest_sha256": sha(server_raw),
              "bridge_before": bridge_before,
              "reuse_tokenize_from": str(args.reuse_tokenize_from) if reused else None})
    stage = "observe"
    try:
        observed = v3.observe_first(args.reset_receipt,
                                     args.output_dir / "observed_first_query.json",
                                     args.base_url, reset)
        require(observed["messages"] == first["messages"] and
                observed["tools"] == first["tools"],
                "fresh actor first request differs from frozen bridge request")
        require(v3.holder_identity(reset, args.reset_receipt, args.holder_unit) == holder,
                "held reset changed during observation")
        stage = "tokenize"
        tokenize = {"model": MODEL, "messages": observed["messages"],
                    "tools": observed["tools"]}
        body = json.dumps(tokenize, separators=(",", ":"), ensure_ascii=False).encode()
        save(args.output_dir / "tokenize.request.body", body)
        raw = acquire_tokenize(body, reused, args.base_url, args.timeout)
        save(args.output_dir / "tokenize.response.body", raw)
        tokenized = json.loads(raw)
        require(tokenized.get("tokens") == first["prompt_token_ids"] and
                tokenized.get("count") == 1302 and
                tokenized.get("max_model_len", 0) >= 1302 + 1024,
                "bridge tokenize IDs or headroom differ")
        require(v3.holder_identity(reset, args.reset_receipt, args.holder_unit) == holder,
                "held reset changed before actor call")
        save_json(args.output_dir / "input_freeze.json", {
            "status": "frozen_before_own_sampling", "case_id": v3.CASE_ID,
            "reset_receipt_sha256": reset_sha, "holder_identity": holder,
            "server_manifest_sha256": sha(server_raw),
            "frozen_first_input_sha256": FIRST_SHA256,
            "reused_tokenize_from": str(args.reuse_tokenize_from) if reused else None,
            "prior_input_freeze_sha256": v3.sha(args.reuse_tokenize_from / "input_freeze.json") if reused else None,
            "observed_first_query_sha256": v3.sha(args.output_dir / "observed_first_query.json"),
            "tokenize_request_sha256": sha(body), "tokenize_response_sha256": sha(raw),
            "prompt_token_ids": tokenized["tokens"], "messages": observed["messages"],
            "tools": observed["tools"], "model_kwargs": observed["model_kwargs"]})
        require(v3.holder_identity(reset, args.reset_receipt, args.holder_unit) == holder,
                "held reset changed after freeze")
        require(bridge_identity(args.bridge_capture_dir, server) == bridge_before,
                "bridge changed before actor call")
        stage = "actor_call"
        result = actor_step(args, reset, observed)
        stage = "receipt"
        bridge_dir = args.bridge_capture_dir
        request_raw = (bridge_dir / "chat.request.body").read_bytes()
        response_raw = (bridge_dir / "chat.response.body").read_bytes()
        save(args.output_dir / "chat.request.body", request_raw)
        save(args.output_dir / "chat.response.body", response_raw)
        response = json.loads(response_raw)
        rows = response_rows(response, tokenized["tokens"])
        import same_engine_server as bridge
        bridge.validate_chat(json.loads(request_raw), first)
        call_freeze = json.loads((bridge_dir / "call_freeze.json").read_text())
        trace = json.loads((bridge_dir / "generation_trace.json").read_text())
        chat_trace = json.loads((bridge_dir / "chat.trace.json").read_text())
        rank_comparison = json.loads((bridge_dir / "rank_comparison.json").read_text())
        require(call_freeze.get("request_sha256") == sha(request_raw) and
                call_freeze.get("input_manifest_sha256") == FIRST_SHA256 and
                call_freeze.get("server_manifest_sha256") == sha(server_raw) and
                call_freeze.get("worker_identity_sha256") ==
                bridge_before["worker_identity_sha256"] and
                trace.get("generated_token_ids") == rows["generated_token_ids"] and
                trace.get("raw_model_logprobs") == rows["selected_raw_model_logprobs"] and
                trace.get("sampling_distribution_logprobs") ==
                rows["selected_sampling_distribution_logprobs"] and
                chat_trace.get("response") == response and
                rank_comparison.get("all_six_within_limits") is True,
                "bridge freeze, generation trace, or six-rank gate differs")
        linkage = link_actor_result(result, response, rows)
        require(v3.holder_identity(reset, args.reset_receipt, args.holder_unit) == holder,
                "held reset changed after actor call")
        receipt = {"schema_version": 1, "status": "one_call_completed",
                   "case_id": v3.CASE_ID, "actor_call_count": result["n_calls"],
                   "input_freeze_sha256": v3.sha(args.output_dir / "input_freeze.json"),
                   "reset_receipt_sha256": reset_sha, "holder_before": holder,
                   "holder_after": holder, "bridge_before": bridge_before,
                   "request_body_sha256": sha(request_raw),
                   "response_body_sha256": sha(response_raw),
                   "bridge_call_freeze_sha256": v3.sha(bridge_dir / "call_freeze.json"),
                   "bridge_generation_trace_sha256": v3.sha(bridge_dir / "generation_trace.json"),
                   "bridge_rank_comparison_sha256": v3.sha(bridge_dir / "rank_comparison.json"),
                   "action": rows,
                   "parser": result["parser"], "tool_result": result["tool_result"],
                   "actor_response_linkage": linkage,
                   "qualified_for_optimizer": False, "long_context_qualified": False}
        save_json(args.output_dir / "actor_receipt.json", receipt)
        return args.output_dir / "actor_receipt.json"
    except BaseException as error:
        save_json(args.output_dir / "failure.json", {"status": "failed", "stage": stage,
                  "error_type": type(error).__name__, "message": str(error),
                  "model_call_may_have_started": stage in ("actor_call", "receipt")})
        raise


def actor_step(args: argparse.Namespace, reset: dict, observed: dict) -> dict:
    """Use DefaultAgent rendering, LiteLLM transport, parser, and one Docker action."""
    sys.path.insert(0, str(MINI))
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(args.output_dir / "empty_mini_config")
    config_dir = args.output_dir / "empty_mini_config"
    if not config_dir.exists():
        config_dir.mkdir(exist_ok=False)
    require(config_dir.is_dir() and not any(config_dir.iterdir()),
            "observed mini config directory is not empty")
    spec = importlib.util.spec_from_file_location("cached_actor_runner", ROOT / "benchmarks/run_one.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig
    from minisweagent.models import get_model

    config = get_config_from_spec(MINI / "minisweagent/config/benchmarks/swebench.yaml")
    for key in ("system_template", "instance_template"):
        config["agent"][key] = config["agent"][key].replace("/testbed", "/workspace")
    config["agent"].update(step_limit=1, cost_limit=0.0, wall_time_limit_seconds=0,
                           max_consecutive_format_errors=1, output_path=None)
    config["model"].update(model_name="hosted_vllm/" + MODEL,
                           cost_tracking="ignore_errors",
                           model_kwargs=config["model"].get("model_kwargs", {}) | {
                               "api_base": args.base_url, "drop_params": True,
                               "timeout": args.timeout, "max_tokens": 1024,
                               "temperature": 1, "top_p": 1, "seed": v3.SEED,
                               "logprobs": True, "top_logprobs": 0,
                               "extra_body": {"return_token_ids": True,
                                              "return_tokens_as_token_ids": True,
                                              "top_k": 0}})
    model = get_model(config=config["model"])
    require(v3.observed_controls(model.config.model_kwargs) | {"timeout": 86400} ==
            observed["model_kwargs"] | {"timeout": 86400},
            "actor model controls differ from observed first query")
    environment = object.__new__(DockerEnvironment)
    environment.config = DockerEnvironmentConfig(
        image=runner.IMAGE, cwd="/workspace", run_args=reset["docker_arguments"],
        timeout=60, container_timeout="1800", interpreter=["bash", "-c"])
    environment.container_id = None
    environment.logger = logging.getLogger("cached_actor.held_environment")
    parser = {}
    tool_result = {}
    original_execute = environment.execute

    def once(raw_messages, **kwargs):
        require(not parser, "second model call blocked")
        messages = model._prepare_messages_for_api(raw_messages)
        require(messages == observed["messages"] and not kwargs,
                "live actor request differs from preflight")
        parser["attempted"] = True
        # Call the installed LiteLLM transport once, bypassing mini-swe-agent's
        # retry wrapper. The bridge separately rejects any second chat request.
        response = model._query(messages, num_retries=0)
        actions = model._parse_actions(response)
        require(len(actions) == 1 and actions[0].get("command"),
                "parser did not return exactly one bash action")
        parser.update({"status": "parsed", "actions": actions,
                       "response": response.model_dump(mode="json")})
        message = response.choices[0].message.model_dump()
        message["extra"] = {"actions": actions, "response": parser["response"],
                            **model._calculate_cost(response), "timestamp": time.time()}
        return message

    def execute_once(action, *a, **kw):
        require(not tool_result, "second tool action blocked")
        require(action == parser["actions"][0], "executed action differs from parser")
        tool_result["attempted"] = True
        output = original_execute(action, *a, timeout=60, **kw)
        tool_result.update({"status": "attempted", "executed_action": action,
                            "output": output})
        save_json(args.output_dir / "tool_attempt.json", tool_result)
        require(output.get("returncode") != -1 and not output.get("exception_info"),
                "Docker tool execution failed or timed out")
        tool_result["status"] = "executed"
        return output

    model.query = once
    environment.execute = execute_once
    try:
        environment.container_id = reset["container_id"]
        agent = get_agent(model, environment, config["agent"], default_type="default")
        task = runner.load_task("fastapi_14301")
        prompt = task["problem_statement"]
        if task.get("hints_text", "").strip():
            prompt += "\n\nHints:\n" + task["hints_text"].strip()
        outcome = agent.run(prompt)
        require(agent.n_calls == 1 and parser.get("status") == "parsed" and
                tool_result.get("status") == "executed" and
                outcome.get("exit_status") == "LimitsExceeded",
                "one-step actor did not parse and execute exactly one action")
        save_json(args.output_dir / "agent_trajectory.json", agent.serialize())
        return {"n_calls": agent.n_calls, "parser": parser, "tool_result": tool_result}
    finally:
        # Borrowed holder container is never owned by this actor's destructor.
        environment.container_id = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-receipt", type=Path, required=True)
    parser.add_argument("--holder-unit", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8023/v1")
    parser.add_argument("--bridge-capture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-tokenize-from", type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    require(0 < args.timeout <= 1500, "bounded HTTP timeout required")
    result = run(args)
    print(v3.sha(result), result, flush=True)


if __name__ == "__main__":
    main()
