"""Original bounded controller; require native cleanup and earned fixture bytes."""
import hashlib
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
WORKER = HERE/"baseline32k-large-attention-fused-op-capture-worker-v1.py"
BASE = HERE/"baseline32k-large-SFT600-observer-controller-v1.py"
BASE_SHA = "ac6ecb8971c0117d222dc8baaf1fce76fe5ce9bf79ee647fbf5d18876dd3b2d2"


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
    raise ValueError("Frozen native capacity controller")
base = load(BASE,"private_frozen_capacity_capture_controller")
worker = load(WORKER,"private_native_capture_worker")
validation_scope = dict(base.validate_observer_outputs.__globals__,worker=worker)
validate_native = FunctionType(base.validate_observer_outputs.__code__,validation_scope,"validate_native")


def validate_observer_outputs(output,results,plan):
    records = validate_native(output,results,plan)
    path = output/"rank2.attention-fixtures/manifest.json"
    worker.require(path.is_file() and path.stat().st_size <= 2**20,"Bounded native fixture manifest")
    manifest = worker.read(path)
    target = worker.capture_source.TARGET
    worker.require(manifest["target"] == target and manifest["rank"] == 2
        and manifest["GPU_UUID"] == plan["GPU_UUIDs"][2]
        and manifest["root_attempt"] == plan["root_admission"]["attempt_id"]
        and manifest["checkpoint_identity"] == plan["checkpoint_identity"]
        and manifest["source_sha256"] == plan["source_sha256"]
        and manifest["original_arithmetic_changed"] is False
        and manifest["numerical_qualified"] is False,
        "Actual original warmup/represented-source/current-checkpoint fixture join")
    worker.require(len(manifest["records"]) == 2
        and {r["label"] for r in manifest["records"]} == {"full256","tail"},"Both full tile and natural tail")
    payload = 0
    for row in manifest["records"]:
        worker.require(row["total_tokens"] == target["actual_tokens"] and row["layer_idx"] == target["layer_idx"]
            and row["query_head_range"] == [24,32] and row["KV_head"] == 3
            and row["query_scale"] == 1 and row["window"] is None and row["actual_original_VJP"] is True
            and row["query_end"]-row["query_start"] == (256 if row["label"] == "full256" else 212),
            "Actual G8/D512 final full/tail native contraction")
        worker.require(set(row["tensors"]) == {"ds_high","ds_low","p_high","p_low","q","incoming"},"Six original operand identities")
        for item in row["tensors"].values():
            endpoint = Path(item["path"])
            worker.require(endpoint.is_absolute() and endpoint.parent == path.parent and not endpoint.is_symlink()
                and endpoint.is_file() and endpoint.stat().st_size == item["bytes"]
                and worker.capture_source.sha(endpoint) == item["sha256"],"Fresh actual fixture bytes")
            payload += item["bytes"]
    worker.require(payload == manifest["payload_bytes"] <= target["maximum_payload_bytes"],"Combined retained payload at most1GiB")
    records[2]["attention_fixture"] = dict(path=str(path),sha256=worker.sha(path),payload_bytes=payload,
        numerical_qualified=False,performance_qualified=False,original_native_cleanup_verified=True)
    return records


namespace = dict(base.main.__globals__, WORKER=WORKER, worker=worker,
    validate_observer_outputs=validate_observer_outputs)
main = FunctionType(base.main.__code__,namespace,"main",base.main.__defaults__,base.main.__closure__)
if __name__ == "__main__":
    main()
