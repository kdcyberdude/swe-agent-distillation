"""Root-only TRAIN19 AP/MF bindings after independent source review and pair closure.
Default off. No queue, GPU, Docker or whole source/payload hashes.
"""
import argparse, copy, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
STEM = "e2b-next-TRAIN19-resume-20261008-"
PREP_SHA = "9e648eb3fd9a3138d71e917daa19e2ad32b4b49eea7e982f327997fd7bb56ef4"
MF_PREP_SHA = "adeee265f9ac24f8e387fef462018e2bc4490007be16ca3c369eaa5bb13f4974"

def read(path):
    assert path.stat().st_size < 8*2**20
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def bind(prep, template, review_path, review_sha, plan_path):
    sources = {**prep["source_sha256"], str(HERE/(STEM+"preparation-v1.json")):PREP_SHA,
               str(HERE/(STEM+"manifest-preparation-v1.json")):MF_PREP_SHA, str(review_path):review_sha}
    plan = copy.deepcopy(prep)
    plan.update(default_off=False, dispatch_admitted=True, hold_reason=None, source_sha256=sources,
                root_source_admission={"path":str(review_path),"sha256":review_sha})
    plan_raw = (json.dumps(plan,indent=2,sort_keys=True)+"\n").encode()
    manifest = copy.deepcopy(template)
    manifest.update(default_off=False,dispatch_allowed=True,hold_reason=None,
                    source_sha256={**sources,str(plan_path):hashlib.sha256(plan_raw).hexdigest()})
    assert len(sources)==454 and len(manifest["source_sha256"])==455
    assert all(plan[k]==v for k,v in prep.items() if k not in ("default_off","dispatch_admitted","hold_reason","source_sha256"))
    assert all(manifest[k]==v for k,v in template.items() if k not in ("default_off","dispatch_allowed","hold_reason","source_sha256"))
    return plan_raw, (json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode()

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--run",action="store_true");a.add_argument("--root-review-sha")
    args=a.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","queue_GPU_calls":0}');return
    assert args.root_review_sha and len(args.root_review_sha)==64
    prep,sha=read(HERE/(STEM+"preparation-v1.json"));assert sha==PREP_SHA
    template,sha=read(HERE/(STEM+"manifest-preparation-v1.json"));assert sha==MF_PREP_SHA
    review_path=HERE/(STEM+"root-source-admission-v1.json");review,sha=read(review_path)
    assert sha==args.root_review_sha and review["schema"]=="root_independent_small_TRAIN19_initial_policy_K6_admission_v1"
    assert review["source_entries_verified"]==451 and review["selected_task"]==prep["selected_task"]
    assert review["preparation"]=={"path":str(HERE/(STEM+"preparation-v1.json")),"sha256":PREP_SHA}
    assert review["manifest_preparation"]=={"path":str(HERE/(STEM+"manifest-preparation-v1.json")),"sha256":MF_PREP_SHA}
    assert review["resources"]==prep["resources"] and review["collector_only_no_optimizer_or_quality_promotion"] is True
    jobs=HERE.parents[1]/"results/training_perf/gpu_queue/jobs"
    for arm in ("control","retain"):
        receipt,_=read(jobs/("sft31_native_CPU_layout_hot7_six_"+arm+"_resume_20261008_v1")/"receipt.json")
        assert receipt["exit_code"]==0 and receipt["reason"]=="completed" and receipt["timed_out"] is False
        assert not receipt.get("resource_violation") and 0<receipt["wall_seconds"]<=990
    plan_path=HERE/(STEM+"admitted-plan-v1.json");manifest_path=HERE/(STEM+"manifest-v1.json")
    assert not plan_path.exists() and not manifest_path.exists()
    plan_raw,manifest_raw=bind(prep,template,review_path,args.root_review_sha,plan_path)
    for path,raw in ((plan_path,plan_raw),(manifest_path,manifest_raw)):
        with path.open("xb") as f:f.write(raw)
    print(json.dumps({"status":"ROOT_BINDINGS_WRITTEN_NO_QUEUE_DISPATCH","AP_SHA":hashlib.sha256(plan_raw).hexdigest(),
                      "MF_SHA":hashlib.sha256(manifest_raw).hexdigest(),"AP_sources":454,"MF_sources":455}))

if __name__ == "__main__":main()
