"""Two exact-token native prompt-density requests; root owns actor admission.

Prompt scores are API-native teacher-forced values. Only the extra generated
token is joined to the V5 sampler tap; no custom learner parity is claimed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import resume_policy_counterexample_probe_v1 as selected
from live_sampler_binding_v2 import bind_captured_completion

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
ACTOR = LAB / "experiments/RESUMACTING4090V2"
UNIT = "grpo-lab-resumacting4090v2.service"
BASE_URL = "http://127.0.0.1:8032/v1"
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
CONFIG_SHA = "607e4932d6b9ebe1177547ae326045bc98ca4035b23b5d23330a9c0e0ccb682b"
THRESHOLDS = {"mean_abs": .02, "max_abs": .1}
SOURCE_PATHS = (
    Path(__file__), Path(selected.__file__), selected.CONFIG,
    LAB / "adapters/live_sampler_binding_v2.py",
    LAB / "adapters/live_sampler_binding_v1.py",
    LAB / "adapters/live_sampler_density_capture_v1.py",
    LAB / "adapters/vllm30_v2_capture_tap_v2.py",
    LAB / "adapters/vllm30_capture_tap_v1.py",
    ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py",
    ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/protocol.py",
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, row):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(row, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked(spec):
    path = Path(spec["path"]).resolve()
    require(path.is_relative_to(ROOT) and sha(path) == spec["sha256"], "Pinned input changed: " + str(path))
    return load(path)


def request_body(case):
    ids = case["prompt"] + case["generated"]
    require(len(ids) + 1 <= 32768, "P+T plus diagnostic token exceeds 32768")
    return {"model": MODEL, "prompt": ids, "max_tokens": 1, "echo": True,
        "logprobs": 0, "prompt_logprobs": 0, "temperature": 1, "top_p": 1,
        "top_k": 0, "min_p": 0, "n": 1, "stream": False,
        "frequency_penalty": 0, "presence_penalty": 0, "repetition_penalty": 1,
        "stop": [], "stop_token_ids": [], "ignore_eos": False, "min_tokens": 0,
        "truncate_prompt_tokens": None, "add_special_tokens": False,
        "return_token_ids": True, "return_tokens_as_token_ids": True,
        "skip_special_tokens": False, "seed": case["seed"]}


def parse_response(case, body, response):
    ids = body["prompt"]
    require(response.get("model") == MODEL and isinstance(response.get("id"), str)
        and len(response.get("choices", [])) == 1, "Wrong response model, identity or choice count")
    choice = response["choices"][0]
    output = choice.get("token_ids")
    require(choice.get("index") == 0 and choice.get("prompt_token_ids") == ids
        and isinstance(output, list) and len(output) == 1
        and type(output[0]) is int and output[0] >= 0, "Exact prompt or one generated token differs")
    logs = (choice.get("logprobs") or {}).get("token_logprobs")
    tokens = (choice.get("logprobs") or {}).get("tokens")
    require(isinstance(logs, list) and len(logs) == len(ids) + 1 and logs[0] is None
        and tokens == [f"token_id:{token}" for token in ids + output]
        and all(type(x) in (float, int) and math.isfinite(x) and x <= 0 for x in logs[1:]),
        "Echo scores or token positions differ")
    prompt_logs = choice.get("prompt_logprobs")
    require(isinstance(prompt_logs, list) and len(prompt_logs) == len(ids) and prompt_logs[0] is None,
        "Independent prompt logprob array missing")
    positions = case["action_positions"]
    require(positions == list(range(len(case["prompt"]), len(ids)))
        and len(positions) == len(case["server_scores"]), "Original action scope changed")
    current = []
    for position in positions:
        value = (prompt_logs[position].get(str(ids[position])) or {}).get("logprob")
        require(type(value) in (float, int) and math.isfinite(value) and value <= 0
            and math.isclose(value, logs[position], rel_tol=0, abs_tol=1e-6),
            "Raw prompt/echo action score differs at " + str(position))
        current.append(value)
    usage = response.get("usage") or {}
    require(usage.get("prompt_tokens") == len(ids) and usage.get("completion_tokens") == 1
        and usage.get("total_tokens") == len(ids) + 1, "Actual combined token count differs")
    # The established sampler binder is chat-shaped. This explicit private view
    # contains only the extra generated token, never the echoed action scores.
    generated_body = {**body, "logprobs": True, "top_logprobs": 0}
    generated_response = {**response, "prompt_token_ids": ids, "choices": [{**choice,
        "logprobs": {"content": [{"token": f"token_id:{output[0]}", "logprob": logs[-1]}]}}]}
    return {"current_native_prompt_logprobs": current, "extra_generated_token_ids": output,
        "extra_generated_logprobs": logs[-1:], "action_positions": positions,
        "generated_only_binding_request": generated_body,
        "generated_only_binding_response": generated_response}


def parity(current, original):
    require(len(current) == len(original) and bool(current), "Every selected action must be compared")
    differences = [abs(a - b) for a, b in zip(current, original, strict=True)]
    require(all(math.isfinite(x) for x in differences), "Nonfinite parity difference")
    mean, maximum = sum(differences) / len(differences), max(differences)
    return {"tokens": len(differences), "mean_abs": mean, "max_abs": maximum,
        "over_max_threshold": sum(x > THRESHOLDS["max_abs"] for x in differences),
        "worst_action_index": differences.index(maximum), "thresholds_unchanged": THRESHOLDS,
        "strict_selected_actions_pass": mean <= THRESHOLDS["mean_abs"] and maximum <= THRESHOLDS["max_abs"]}


def checkpoint_gate(spec):
    receipt = checked(spec)
    path = (ROOT / "models" / MODEL / "model.safetensors").resolve()
    info = path.stat()
    identity = receipt["current_file_identity"]
    require(receipt.get("status") == "pass" and receipt.get("original_full_hash_matches") is True
        and receipt.get("model_modified") is False and receipt.get("sha256") == selected.read(selected.CONFIG)["base_sha256"]
        and Path(receipt["model_path"]).resolve() == path
        and receipt.get("boot_id") == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            == tuple(identity[key] for key in ("device", "inode", "size", "mtime_ns")),
        "Fresh root full-hash checkpoint identity changed")
    return receipt


def service_gate(binding):
    actor = binding["acting"]
    owner = actor["original_service_owner"]
    require(Path(actor["artifact_root"]).resolve() == ACTOR and actor["unit"] == UNIT
        and actor["base_url"] == BASE_URL and Path(actor["owner_path"]).resolve() == ACTOR / "parent_owned_v1.json"
        and load(actor["owner_path"]) == owner and owner["unit"] == UNIT,
        "Exact root-selected actor owner required")
    live = dict(line.split("=", 1) for line in subprocess.check_output(
        ["systemctl", "--user", "show", UNIT, "-p", "MainPID", "-p", "InvocationID",
         "-p", "ActiveState", "-p", "ControlGroup"], text=True, timeout=8).splitlines())
    require(live.get("ActiveState") == "active" and int(live["MainPID"]) == owner["main_pid"]
        and live["InvocationID"] == owner["invocation_id"] and live["ControlGroup"] == owner["control_group"],
        "Actor process or invocation changed")
    workers = actor["workers"]
    require(len(workers) == 3 and sorted(w["pp_rank"] for w in workers) == [0, 1, 2]
        and len({w["pid"] for w in workers}) == 3, "All three actual PP workers required")
    for process in [owner, *workers]:
        directory = Path("/proc") / str(process.get("main_pid", process.get("pid")))
        ticks = int((directory / "stat").read_text().rsplit(")", 1)[1].split()[19])
        groups = [line.split(":", 2)[-1] for line in (directory / "cgroup").read_text().splitlines()]
        require(ticks == process.get("main_start_ticks", process.get("start_ticks"))
            and owner["control_group"] in groups, "Original actor worker PID/start/cgroup changed")
    config = ACTOR / "server_config.json"
    require(sha(config) == actor["server_config_sha256"], "Root-bound server configuration changed")
    argv = load(config)["argv"]
    require(argv[argv.index("--logprobs-mode") + 1] == "raw_logprobs"
        and argv[argv.index("--max-model-len") + 1] == "32768"
        and argv[argv.index("--pipeline-parallel-size") + 1] == "3"
        and "--no-async-scheduling" in argv and "--lora-modules" not in argv,
        "Native raw-logprob PP3 base32k serving controls changed")


def native_join(binding, body, response, parsed):
    matches = [(path, load(path)) for path in (ACTOR / "capture").glob("terminal-*.json")
               if load(path).get("request_id") == response["id"]]
    require(len(matches) == 1, "One actual native terminal required")
    terminal_path, terminal = matches[0]
    native = terminal["native_request_id"]
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in binding["acting"]["workers"] if worker["pp_rank"] == 2)
    step_paths = list((ACTOR / "capture").glob(f'worker-{last["pid"]}-{digest[:24]}-*.json'))
    steps = sorted([load(path) for path in step_paths], key=lambda row: row["position"])
    require(len(steps) == 1 and steps[0]["pid"] == last["pid"]
        and steps[0]["prompt_token_count"] == len(body["prompt"]), "One actual PP-last generated sampler step required")
    joined = bind_captured_completion(steps=steps, terminal=terminal,
        request_body=parsed["generated_only_binding_request"],
        response=parsed["generated_only_binding_response"], http_status=200)
    prompt_sha = hashlib.sha256(json.dumps(body["prompt"], separators=(",", ":")).encode()).hexdigest()
    proof = checkpoint_gate(binding["current_checkpoint_full_hash_and_identity"])
    links = []
    for worker in binding["acting"]["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        resident = ACTOR / "resident" / f"resident-pp{rank}-{pid}.json"
        pre = ACTOR / "resident" / f"request-pp{rank}-{pid}-{digest}.json"
        post = ACTOR / "resident" / f"post-request-pp{rank}-{pid}-{digest}.json"
        r, a, b = load(resident), load(pre), load(post)
        common = {"pid": pid, "pp_rank": rank, "native_request_id": native,
            "invocation_id": binding["acting"]["original_service_owner"]["invocation_id"],
            "policy_version": "base", "loaded_lora_adapter_ids": []}
        identity = proof["current_file_identity"]
        source = r["checkpoint"]
        require(all(a.get(key) == value and b.get(key) == value for key, value in common.items())
            and all(r.get(key) == common[key] for key in ("pid", "pp_rank", "invocation_id", "policy_version", "loaded_lora_adapter_ids"))
            and r["max_model_len"] == 32768
            and a.get("lora_request", "missing") is None and a["prompt_sha256"] == prompt_sha
            and a["prompt_token_count"] == len(body["prompt"])
            and a["resident_receipt_sha256"] == b["resident_receipt_sha256"] == sha(resident)
            and b["request_receipt_sha256"] == sha(pre) and b["selected_base_identity_unchanged"] is True
            and (source["device"], source["inode"], source["size_bytes"], source["mtime_ns"])
                == tuple(identity[key] for key in ("device", "inode", "size", "mtime_ns"))
            and source["recorded_full_sha256"] == proof["sha256"],
            "All-PP current checkpoint/prompt/zero-LoRA native join differs")
        links.append({"pp_rank": rank, "pid": pid, "resident_path": str(resident), "resident_sha256": sha(resident),
            "before_path": str(pre), "before_sha256": sha(pre), "after_path": str(post), "after_sha256": sha(post)})
    return {"generated_only_native_sampler_join": joined, "all3PP_base_zero_LoRA_receipts": links,
        "native_terminal": {"path": str(terminal_path), "sha256": sha(terminal_path)},
        "native_sampler_steps": [{"path": str(path), "sha256": sha(path)} for path in step_paths],
        "prompt_density_sampler_tapped": False, "full_resident_weights_byte_equivalence_claim": False}


def preflight(path):
    path = Path(path).resolve()
    binding = load(path)
    require(path.is_relative_to(LAB / "experiments") and binding.get("schema_version") == 1
        and binding.get("root_authorized_once") is True and binding.get("request_count") == 2
        and binding.get("hard_timeout_seconds") == 600 and binding.get("optimizer_admission") is False,
        "Root-admitted bounded diagnostic manifest required")
    for source in SOURCE_PATHS:
        relative = str(source.relative_to(ROOT))
        require(binding["source_sha256"].get(relative) == sha(source), "Missing or changed source pin: " + relative)
    require(binding["selected_case_configuration"] == {"path": str(selected.CONFIG), "sha256": CONFIG_SHA}
        and sha(selected.CONFIG) == CONFIG_SHA, "Original immutable selected-case configuration changed")
    cases = selected.selected_cases(load(selected.CONFIG))
    require([len(case["generated"]) for case in cases] == [35, 289]
        and sum(len(case["generated"]) for case in cases) == 324, "All 324 original action scores required")
    checkpoint_gate(binding["current_checkpoint_full_hash_and_identity"])
    return binding, cases


def run(path, output):
    binding, cases = preflight(path)
    output = Path(output).resolve()
    require(output.is_relative_to(Path(path).resolve().parent) and not output.exists(), "Fresh diagnostic output required")
    output.mkdir(mode=0o700)
    start = time.monotonic()
    rows = []
    result = {"kind": "actual_native_current_density_two_case_probe_v1", "schema_version": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": sha(path),
        "status": "started", "request_count": 0, "optimizer_admission": False,
        "whole_K6_training_admission": False, "custom_learner_parity_passed": False,
        "density_basis": "independently recomputed API-native prompt logprobs; generated token separately sampler-tapped",
        "thresholds_unchanged": THRESHOLDS}
    def timeout_handler(_number, _frame):
        raise TimeoutError("Hard 600-second probe bound reached")
    previous = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(600)
    try:
        for ordinal, case in enumerate(cases):
            service_gate(binding)
            body = request_body(case)
            encoded = json.dumps(body, separators=(",", ":")).encode()
            request = Request(BASE_URL + "/completions", encoded, {"Content-Type": "application/json"})
            save(output / f"case_{ordinal}_request.json", body)
            requested = time.monotonic()
            try:
                with build_opener(NoRedirect).open(request, timeout=min(280, 600 - (requested - start))) as stream:
                    raw = stream.read(8 * 1024 * 1024 + 1)
                    status = stream.status
            except HTTPError as error:
                raw, status = error.read(8 * 1024 * 1024 + 1), error.code
            require(len(raw) <= 8 * 1024 * 1024, "Bounded HTTP response exceeded")
            save(output / f"case_{ordinal}_actual_HTTP.json", {"http_status": status,
                "endpoint": BASE_URL + "/completions", "request_body_utf8": encoded.decode(),
                "response_body_utf8": raw.decode(), "request_body_sha256": hashlib.sha256(encoded).hexdigest(),
                "response_body_sha256": hashlib.sha256(raw).hexdigest()})
            require(status == 200, "Actual native HTTP request failed")
            response = json.loads(raw)
            parsed = parse_response(case, body, response)
            joined = native_join(binding, body, response, parsed)
            service_gate(binding)
            row = {"ordinal": ordinal, "case_label": case["case_label"], "rollout_id": case["rollout_id"],
                "episode_segment_index": case["episode_segment_index"], "resum_segment_index": case["resum_segment_index"],
                "original_behavior_scores_immutable": case["server_scores"],
                "current_native_prompt_logprobs": parsed["current_native_prompt_logprobs"],
                "action_positions": case["action_positions"], "prompt_tokens": len(body["prompt"]),
                "combined_tokens": len(body["prompt"]) + 1, "response_id": response["id"],
                "parity": parity(parsed["current_native_prompt_logprobs"], case["server_scores"]),
                "joined": joined, "elapsed_seconds": time.monotonic() - requested}
            save(output / f"case_{ordinal}_verified.json", row)
            rows.append(row)
            result["request_count"] = len(rows)
        metrics = parity([score for row in rows for score in row["current_native_prompt_logprobs"]],
                         [score for case in cases for score in case["server_scores"]])
        result.update(status="complete_two_native_current_density_requests", selected_action_tokens=324,
            aggregate_parity=metrics, every_case_strict_pass=all(row["parity"]["strict_selected_actions_pass"] for row in rows),
            rows=rows, current_density_independently_recomputed=True, original_behavior_scores_replaced=False,
            prompt_density_sampler_tapped=False, extra_generated_tokens_all3PP_zero_LoRA_joined=True,
            scope="Two historical full-context cases only. No optimizer, custom learner parity, full K6 or derivative qualification.")
    except BaseException:
        result.update(status="failed_preserved", error=traceback.format_exc(limit=20), rows=rows)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        result.update(elapsed_seconds=time.monotonic() - start, finished_utc=datetime.now(timezone.utc).isoformat())
        save(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.manifest)
        print(json.dumps({"status": "CPU_preflight_pass", "HTTP_requests": 0, "CUDA_initialized": False}))
    else:
        require(args.output_dir is not None, "Fresh output directory required")
        value = run(args.manifest, args.output_dir)
        print(json.dumps({key: value[key] for key in ("status", "request_count", "selected_action_tokens", "aggregate_parity")}))
