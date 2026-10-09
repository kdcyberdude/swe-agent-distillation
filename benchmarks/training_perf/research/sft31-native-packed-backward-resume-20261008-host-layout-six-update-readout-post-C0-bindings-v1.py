"""Small actual metadata bindings after BOTH original GPU operations CLOSED0.
No producer/reader/queue changes or payload, data, source-archive rehash.
"""
import hashlib, json, os, resource, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
STEM = "sft31-native-packed-backward-resume-20261008-host-layout-six-update-"
PROPOSAL_SHA = "58cdccb6dd9683ace2af17c9c935f63aa149b3ad9f0a3684893faeca42b3d5f2"

def identity(path):
    path = Path(path)
    assert path.stat().st_size <= 8 * 2**20, "Bounded metadata only"
    raw = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}, json.loads(raw)

def main():
    assert sorted(os.sched_getaffinity(0)) == [47] and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert all(os.environ[k] == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20))
    began = time.monotonic()
    original, proposal = identity(HERE/(STEM+"readout-latebinding-preparation-v1.json"))
    assert original["sha256"] == PROPOSAL_SHA
    operations = {}
    for arm, old in proposal["actual_GPU_operation_bindings"].items():
        job = Path(old["job_record"]["path"]).parent
        refs, values = {}, {}
        for name, path in {"job":job/"job.json", "launch":job/"launch.json", "receipt":job/"receipt.json",
                           "result":job/"worker/result.json", "quality":job/"worker/quality.json"}.items():
            refs[name], values[name] = identity(path)
        mf_ref, mf = identity(old["manifest"]["path"])
        assert mf_ref["sha256"] == refs["job"]["sha256"] == old["manifest"]["sha256"]
        launch, receipt = values["launch"], values["receipt"]
        assert receipt["exit_code"] == 0 and receipt["reason"] == "completed" and receipt["timed_out"] is False
        assert not receipt.get("resource_violation") and 0 < receipt["wall_seconds"] <= mf["timeout_seconds"]
        assert len(mf["source_sha256"]) == 401 and mf["source_sha256"] == launch["source_sha256"]
        assert receipt["label"] == mf["label"] == job.name and receipt["gpus"] == launch["gpus"] == mf["gpus"]
        assert receipt["command"] == launch["command"]
        operations[arm] = {"actual_metadata_byte_identities": refs, "CLOSED0_metadata_gate": True,
                           "archive_inventory_count": 401, "archive_and_quality_strict_readout_pending": True}
    out = {"schema":"held_actual_post_CLOSED0_six_update_CPU_closure_preparation_v1",
           "default_off":True, "dispatch_allowed":False, "prior_latebinding_proposal":original,
           "postclosure_binding_source":{"path":str(Path(__file__).resolve()),"sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
           "actual_GPU_operations":operations, "proposed_CPU_admitted_plan":proposal["proposed_CPU_admitted_plan"],
           "CPU_source_closure_instructions":proposal["root_CPU_latebinding_steps"],
           "recorded_metadata_refs_are_root_review_evidence_only":True,
           "original_exact_CPU_closure_not_extended_by_producer_outputs":True,
           "strict_readout_or_quality_decision_performed":False,
           "queue_compatibility":proposal["queue_compatibility"],
           "resources":{"affinity":[47],"math_threads":1,"AS_RSS_limit_bytes":128*2**20,
                        "actual_VmHWM_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"seconds":time.monotonic()-began}}
    with (HERE/(STEM+"readout-post-C0-closure-preparation-v1.json")).open("x") as f:
        f.write(json.dumps(out,indent=2,sort_keys=True)+"\n")

if __name__ == "__main__":
    main()
