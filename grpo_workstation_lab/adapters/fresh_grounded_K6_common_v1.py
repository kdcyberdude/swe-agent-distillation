"""Current TRAIN roles and root-supplied live actor bindings for fresh K=6."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import FunctionType, SimpleNamespace
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path[:0] = [str(LAB / "adapters"), str(LAB / "orchestration"), str(ROOT / "benchmarks")]

MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_SHA256 = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [] if not Path(path).exists() else [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def train_task(instance):
    ids = load(ROOT / "benchmarks/task_ids.json")
    number = ids.index(instance) + 1
    contract = load(LAB / "configs/evaluation_contract_v2.json")
    require(any(task["instance_id"] == instance and task["task_number"] == number
        for cluster in contract["partitions"]["train"] for task in cluster["tasks"]),
        "Current evaluation contract TRAIN task required")
    legacy = load(ROOT / "benchmarks/resum_task_splits.json")
    return number, instance in legacy["excluded_development_ids"]


def validate_binding(binding):
    require(binding.get("schema_version") == 1 and binding.get("root_authorized_once") is True,
            "Explicit root actor binding required")
    for name in ("acting", "summary"):
        service = binding[name]
        artifact = Path(service["artifact_root"]).resolve()
        require(artifact.is_relative_to(LAB / "experiments"), "Actor artifact escaped lab")
        require(Path(service["owner_path"]).resolve() == artifact / "parent_owned_v1.json",
                "Exact root actor owner path required")
        endpoint = urlsplit(service["base_url"])
        require(endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1"
            and endpoint.path == "/v1" and endpoint.port is not None,
            "Exact loopback actor endpoint required")
        require(service["unit"].startswith("grpo-lab-") and service["unit"].endswith(".service"),
                "Scoped lab actor unit required")
    workers = binding["acting"]["workers"]
    require(binding["acting"].get("native_capture_required") is True
        and sorted(worker["pp_rank"] for worker in workers) == [0, 1, 2]
        and len({worker["pid"] for worker in workers}) == 3,
        "Acting policy requires all three native capture workers")
    policy = binding["policy"]
    require(bool(policy["version"]) and bool(policy["alias"]) and bool(policy["checkpoint"]),
            "Actual policy version, alias and checkpoint required")
    require((policy["version"] == "base") == (policy["alias"] == MODEL),
            "Base or distinct updated policy alias required")
    if policy["version"] != "base":
        require(len(policy["checkpoint"]) == 64 and all(c in "0123456789abcdef" for c in policy["checkpoint"]),
                "Updated policy requires exact adapter tensor SHA256")
    return binding


def service_manifest(binding, name):
    service = binding[name]
    owner = service["original_service_owner"]
    require(load(service["owner_path"]) == owner, "Root-bound original actor owner receipt changed")
    result = {"original_service_owner": owner,
              "workers": service.get("workers", []),
              "server_config_sha256": service["server_config_sha256"]}
    if name == "acting" and binding["policy"]["version"] != "base":
        result["adapter_tensor_sha256"] = binding["policy"]["checkpoint"]
    return result


def actor_scope(binding, name):
    service = binding[name]
    return SimpleNamespace(ARTIFACT=Path(service["artifact_root"]), UNIT=service["unit"],
                           controls=SimpleNamespace(MODEL=MODEL))


def service_gate(binding, name):
    service = binding[name]
    manifest = service_manifest(binding, name)
    owner = manifest["original_service_owner"]
    require(owner["unit"] == service["unit"], "Original actor unit changed")
    properties = dict(line.split("=", 1) for line in subprocess.check_output(
        ["systemctl", "--user", "show", service["unit"], "-p", "MainPID", "-p", "InvocationID",
         "-p", "ActiveState", "-p", "ControlGroup"], text=True, timeout=8).splitlines())
    require(properties.get("ActiveState") == "active" and int(properties["MainPID"]) == owner["main_pid"]
        and properties["InvocationID"] == owner["invocation_id"]
        and properties["ControlGroup"] == owner["control_group"], "Original actor process/invocation changed")
    for item in [owner, *manifest["workers"]]:
        process = Path("/proc") / str(item.get("main_pid", item.get("pid")))
        ticks = int((process / "stat").read_text().rsplit(")", 1)[1].split()[19])
        groups = [line.split(":", 2)[-1] for line in (process / "cgroup").read_text().splitlines()]
        require(ticks == item.get("main_start_ticks", item.get("start_ticks"))
                and owner["control_group"] in groups, "Original actor worker changed")
    require(sha(Path(service["artifact_root"]) / "server_config.json") == service["server_config_sha256"],
            "Original actor server config changed")


def native_join(binding, body, response):
    import postupdate27_sync_probe_v2 as frozen_probe
    import live_sampler_binding_v2 as sampler
    if binding["policy"]["version"] == "base":
        return base_native_join(binding, body, response, sampler.bind_captured_completion)
    function = FunctionType(frozen_probe.join.__code__, {**frozen_probe.__dict__,
        "actor": actor_scope(binding, "acting"), "bind_captured_completion": sampler.bind_captured_completion})
    return function(service_manifest(binding, "acting"), body, response)


def base_native_join(binding, body, response, bind_completion):
    """Join the unchanged zero-adapter v5 receipts, without inventing adapter fields."""
    service = binding["acting"]
    manifest = service_manifest(binding, "acting")
    artifact = Path(service["artifact_root"])
    require(body["model"] == MODEL, "Base capture must select the frozen base alias")
    matches = [(path, load(path)) for path in (artifact / "capture").glob("terminal-*.json")]
    matches = [(path, record) for path, record in matches if record.get("request_id") == response["id"]]
    require(len(matches) == 1, "One actual native terminal join required")
    terminal_path, terminal = matches[0]
    native = terminal["native_request_id"]
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in manifest["workers"] if worker["pp_rank"] == 2)
    steps = sorted((load(path) for path in (artifact / "capture").glob(
        "worker-%d-%s-*.json" % (last["pid"], digest[:24]))), key=lambda row: row["position"])
    prompt = response["prompt_token_ids"]
    prompt_sha = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    require(steps and all(step.get("pid") == last["pid"]
        and step.get("position") == index and step.get("prompt_sha256") == prompt_sha
        and step.get("prompt_token_count") == len(prompt) for index, step in enumerate(steps)),
        "Actual last-PP worker prompt/PID/positions differ")
    joined = bind_completion(steps=steps, terminal=terminal, request_body=body,
                             response=response, http_status=200)
    require(len(prompt) + len(joined["generated_token_ids"]) <= 32768, "Combined 32k ceiling exceeded")
    links = []
    for worker in manifest["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        resident_path = artifact / "resident" / ("resident-pp%d-%d.json" % (rank, pid))
        require(Path(worker["resident_path"]) == resident_path
            and sha(resident_path) == worker["resident_sha256"], "Bound resident load receipt changed")
        resident = load(resident_path)
        pre = artifact / "resident" / ("request-pp%d-%d-%s.json" % (rank, pid, digest))
        post = artifact / "resident" / ("post-request-pp%d-%d-%s.json" % (rank, pid, digest))
        a, b = load(pre), load(post)
        common = {"schema_version": 1, "pid": pid, "pp_rank": rank, "boot_id": resident["boot_id"],
            "invocation_id": manifest["original_service_owner"]["invocation_id"],
            "policy_version": "base", "loaded_lora_adapter_ids": []}
        require(all(resident.get(key) == value for key, value in common.items())
            and all(a.get(key) == value and b.get(key) == value for key, value in
                {**common, "native_request_id": native, "resident_receipt_sha256": sha(resident_path)}.items())
            and a.get("event") == "zero_adapter_request_registered" and a.get("lora_request", "missing") is None
            and a.get("prompt_sha256") == prompt_sha and a.get("prompt_token_count") == len(prompt)
            and b.get("event") == "selected_base_unchanged_after_native_finish"
            and b.get("request_receipt_sha256") == sha(pre)
            and b.get("selected_base_identity_unchanged") is True
            and b.get("selected_tensors") == resident["selected_tensors"]
            and b.get("quant_samples") == resident["quant_samples"]
            and type(a.get("time_ns")) is int and type(b.get("time_ns")) is int
            and b["time_ns"] >= a["time_ns"], "All-PP zero-adapter/prompt/selected-base finish differs")
        links.append({"pp_rank": rank, "before_path": str(pre), "before_sha256": sha(pre),
                      "after_path": str(post), "after_sha256": sha(post),
                      "resident_path": str(resident_path), "resident_sha256": sha(resident_path)})
    return {"native": joined, "all_pp": links, "native_terminal_sha256": sha(terminal_path)}
