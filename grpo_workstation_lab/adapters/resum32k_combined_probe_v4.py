"""One source-reviewed raw-token capacity request against the owned QAT service."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qatservicev7_eval_parent_support_v1 as support
from gemma_tiled_kernel_launch_v2 import publish
from competition_context_budget_v1 import output_budget

OUT = ROOT / "grpo_workstation_lab/experiments/RESUM32KCOMBINED4"
MANIFEST = OUT / "manifest.json"
TOKENS = OUT / "input_token_ids.json"
SERVICE = support.OUT
COUNT = 16384


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def consume(events, expected_prompt, observe=lambda _: None):
    generated, prompt, usage, finish = [], None, None, None
    for event in events:
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index") != 0:
                raise ValueError("Unexpected completion choice")
            if choice.get("prompt_token_ids") is not None:
                if prompt is not None:
                    raise ValueError("Duplicate prompt token IDs")
                prompt = choice["prompt_token_ids"]
            ids = choice.get("token_ids") or []
            if any(type(value) is not int or value < 0 for value in ids):
                raise ValueError("Invalid generated token IDs")
            generated.extend(ids)
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
        observe(len(generated))
    count = len(expected_prompt)
    expected_usage = {"prompt_tokens": count, "completion_tokens": count, "total_tokens": 2 * count}
    if (prompt != expected_prompt or len(generated) != count or finish != "length"
            or usage is None or any(usage.get(key) != value for key, value in expected_usage.items())):
        raise ValueError("Actual input/output IDs, final usage or length termination differs")
    return {"input_tokens": len(prompt), "output_tokens": len(generated),
            "generated_token_ids_sha256": hashlib.sha256(json.dumps(generated).encode()).hexdigest(),
            "usage": usage, "finish_reason": finish}


def checked_manifest(execute=False):
    manifest = json.loads(MANIFEST.read_text())
    candidate = OUT / "candidate_manifest.json"
    original = json.loads(candidate.read_text())
    for key in original.keys() - {"status", "independent_review"}:
        if manifest.get(key) != original[key]:
            raise ValueError("Frozen request controls changed")
    for name, digest in manifest["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Request source or prepared input changed: " + name)
    if execute:
        review = manifest["independent_review"] or {}
        report = Path(review.get("artifact_path", ""))
        decision = json.loads(report.read_text())
        if (sha(report) != review.get("artifact_sha256") or decision.get("decision") != "approved"
                or decision.get("approval_marker") != "APPROVED_RESUM32KCOMBINED4"
                or decision.get("candidate_manifest_sha256") != sha(candidate)
                or decision.get("source_sha256") != manifest["source_sha256"]):
            raise ValueError("Exact request/source review absent or changed")
    return manifest


def wait_for_lease():
    deadline = time.monotonic() + 10
    while True:
        state = json.loads((ROOT / "grpo_workstation_lab/orchestration/state.json").read_text())
        lease = [row for row in state["active_lab_jobs"] if row["id"] == "RESUM32KCOMBINED4"]
        if len(lease) == 1 and (OUT / "launch.json").is_file():
            return lease[0]
        if len(lease) > 1:
            raise ValueError("Duplicate request leases")
        if time.monotonic() >= deadline:
            raise TimeoutError("Original request lease/launch receipt did not arrive within ten seconds")
        time.sleep(.1)


def run():
    import httpx
    import qatservicev7_attest as attest

    manifest = checked_manifest(execute=True)
    lease = wait_for_lease()
    if (lease.get("main_pid_at_launch") != str(os.getpid())
            or any(lease.get(key) != manifest["resource_request"][key] for key in
                   ("gpu_uuids", "ports", "cpu_threads", "host_ram_peak_gib_estimate",
                    "host_ram_reserve_gib", "docker_slots", "timeout_seconds", "artifact_root"))):
        raise ValueError("Original request lease differs")
    launch = json.loads((OUT / "launch.json").read_text())
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    if invocation is None or launch["source_sha256"].get(str(MANIFEST.relative_to(ROOT))) != sha(MANIFEST):
        raise ValueError("Original request launcher differs")
    request_owner = support.identity(support.Ops(), "grpo-lab-resum32kcombined4.service",
        [manifest["command"][-3:]], invocation=invocation.group(1))
    publish(OUT / "request_identity.json", {**request_owner, "manifest_sha256": sha(MANIFEST)})
    ids = json.loads(TOKENS.read_text())
    if len(ids) != COUNT or any(type(value) is not int or value < 0 for value in ids):
        raise ValueError("Prepared prompt is not exactly 16384 token IDs")
    owner = json.loads((SERVICE / "parent_service_owned.json").read_text())
    def owned():
        current = support.identity(support.Ops(), support.SERVICE,
            owner["allowed_cmdlines"], invocation=owner["invocation_id"])
        if any(current[key] != owner[key] for key in ("main_pid", "main_start_ticks", "control_group")):
            raise ValueError("Original serving process changed")
    owned()
    active_since = support.Ops().run(["systemctl", "--user", "show", support.SERVICE,
        "--property=ActiveEnterTimestampMonotonic", "--value"], timeout=8)
    if active_since.returncode or 7200 - (time.monotonic() - int(active_since.stdout) / 1e6) < 3990:
        raise ValueError("Serving lifetime cannot cover the request and cleanup bounds")
    promotion = json.loads((SERVICE / "promotion.json").read_text())
    if (promotion.get("status") != "promoted" or promotion["invocation_id"] != owner["invocation_id"]
            or sha(SERVICE / "pre_request_attestation.json") != promotion["attestation_sha256"]):
        raise ValueError("Original serving promotion differs")
    attest.witness.UNIT, attest.witness.CGROUP = attest.UNIT, attest.CGROUP
    snapshot = attest.witness.live_snapshot()
    receipt = attest.attest_snapshot(snapshot, attest.source_gate())
    if attest._stable(snapshot) != attest._stable(attest.witness.live_snapshot()):
        raise ValueError("Serving identity changed during request admission")
    publish(OUT / "request_pre_attestation.json", receipt)
    body = {"model": "gemma-4-31b-it-qat-w4a16-ct", "prompt": ids, "n": 1,
        "max_tokens": output_budget(len(ids), COUNT), "min_tokens": COUNT, "ignore_eos": True, "temperature": 0,
        "seed": 42, "stream": True, "stream_options": {"include_usage": True},
        "return_token_ids": True}
    publish(OUT / "request.json", body)
    started, checked = time.monotonic(), 0
    def observe(count):
        nonlocal checked
        if time.monotonic() - started > 3600:
            raise TimeoutError("One-hour request bound reached")
        if time.monotonic() - checked >= 10:
            owned()
            progress = {"status": "running", "generated_tokens": count,
                        "elapsed_seconds": time.monotonic() - started}
            temporary = OUT / "progress.tmp"
            temporary.write_text(json.dumps(progress) + "\n")
            temporary.replace(OUT / "progress.json")
            checked = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(300, connect=10)) as client:
        with client.stream("POST", "http://127.0.0.1:8023/v1/completions", json=body) as response:
            publish(OUT / "response_headers.json", {"status": response.status_code,
                    "headers": dict(response.headers)})
            response.raise_for_status()
            with (OUT / "response.sse").open("x") as raw:
                def events():
                    for line in response.iter_lines():
                        raw.write(line + "\n")
                        raw.flush()
                        if line == "data: [DONE]":
                            break
                        if line.startswith("data: "):
                            yield json.loads(line[6:])
                result = consume(events(), ids, observe)
    owned()
    publish(OUT / "result.json", {"status": "passed_actual_16384_input_and_16384_output_within_32768_combined",
        **result, "elapsed_seconds": time.monotonic() - started,
        "service_invocation_id": owner["invocation_id"], "manifest_sha256": sha(MANIFEST),
        "request_sha256": sha(OUT / "request.json"), "response_sha256": sha(OUT / "response.sse"),
        "interpretation": "Forced-length 16384+16384 raw-token request within32768 combined. Server configured32768; prompt plus output exactly32768 within competition budget. No task-quality or training claim."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        checked_manifest()
        print(json.dumps({"dry_run": True, "HTTP_requests": 0, "GPU_load": False}))
    else:
        try:
            run()
        except Exception as error:
            publish(OUT / "failure.json", {"status": "failed_capacity_request", "error": repr(error)})
            raise
