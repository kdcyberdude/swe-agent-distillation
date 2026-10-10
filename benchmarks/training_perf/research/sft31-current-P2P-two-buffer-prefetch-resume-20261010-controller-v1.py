"""Exclusive six-card one-update prefetch correctness controller; default off."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "worker-v1.py"), "held_forward_prefetch_worker")
prior = load(HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-controller-v1.py",
             "pristine_centered_controller_source")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require


def verify_prefetch(active):
    rows = [worker.read(active / f"raw-resident-route-rank{rank}.json") for rank in range(6)]
    require(all(row["rank"] == rank and row["completed"] and not row["primary_failure_retained"]
                and row["actual_training_updates"] == 1 for rank, row in enumerate(rows)),
            "All-rank genuine Adam1 and clean scope completion")
    records = [row["stats"]["two_buffer_prefetch"] for row in rows]
    require(all(record["completed"] and record["cleanup_errors"] == []
                and record["slots_released"] for record in records), "All prefetch slots safely retired")
    require(all(record["issue_ledger"] == records[0]["issue_ledger"] for record in records),
            "Identical all-rank raw collective issue sequence")
    require(all(row["stats"]["raw_gathers_started"] == row["stats"]["raw_gathers_returned"] == 237
                and row["stats"]["owner_layer_visits"] == 240
                and row["stats"]["raw_peak_bytes"] <= worker.CAP
                and row["stats"]["owned_raw_released"] for row in rows),
            "Original gather/visit counts, raw cap and actual release")
    worker.write(active / "all-rank-prefetch-closure.json", {
        "passed": True, "raw_issue_ledger_matches": True, "records": records,
        "qualification": {"numerical": False, "pilot_training_quality": False,
                          "broader_quality": False, "controlled_gain": False, "sustained_MFU": False}})


def controller_source():
    source = prior.controller_source()
    marker = "        write(output/'result.json',"
    seams = (("sft31-current-attention-centered-BF16-training-resume-20261010-worker-v1.py", PREFIX + "worker-v1.py"),
             (marker, "        verify_prefetch(active)\n\n" + marker),
             ("CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD",
              "FORWARD_P2P_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD"),
             ("'inner_MLP_checkpoint_bypassed':True,", "'inner_MLP_checkpoint_bypassed':True,'forward_P2P_prefetch':True,"),
             ("Six-way raw byte shards plus one synchronous layer",
              "Six-way raw byte shards plus two bounded raw slots with forward-only prefetch"))
    result = worker.routed(source, seams)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "Unique controller inverse seam")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source,
            "Exact unchanged controller lifetime, lease, observer and resource inverse")
    return result


def run(output):
    scope = {**vars(prior.prior.prior.prior.prior.prior.grouped.original),
             "__file__": str(Path(__file__).resolve()), "PREP": PREP, "AP": AP,
             "admission": worker.admission, "verify_prefetch": verify_prefetch}
    exec(compile(controller_source(), __file__ + ":private_forward_prefetch_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.output, "Exact new prefetch controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s prefetch controller")))
    signal.alarm(285)
    try:
        run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
