"""Small source/inverse/schema and receipt-predicate proof; never runs close."""
import argparse
import ast
from contextlib import redirect_stdout
import copy
import hashlib
import importlib.abc
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "triton", "numpy", "transformers", "safetensors", "vllm", "cupy"}:
            raise RuntimeError("Source and metadata proof only")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90s metadata-reader source proof")))
    signal.alarm(90)
    assert os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(os.environ.get(key) == "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    blocker = BlockFramework()
    sys.meta_path.insert(0, blocker)
    reads, checks = {"bytes": 0}, []

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, Path)):
            return
        path, mode = Path(os.fsdecode(args[0])), args[1]
        if mode is not None and "r" not in mode:
            return
        if path.suffix == ".safetensors" or path.name.endswith(".trace.json"):
            raise RuntimeError("No tensor or raw trace reads")
        if path.is_file():
            reads["bytes"] += path.stat().st_size
            if reads["bytes"] > 32 * 2**20:
                raise RuntimeError("32MiB source/metadata open-byte cap")

    sys.addaudithook(audit)

    def check(value, label):
        if not value:
            raise AssertionError(label)
        checks.append(label)

    try:
        proposal = json.loads((HERE / (PREFIX + "runtime-reader-proposal-v1.json")).read_text())
        path = HERE / (PREFIX + "runtime-reader-v1.py")
        source = path.read_text()
        inverse = source
        for before, after in reversed(proposal["whole_prior_reader_inverse"]):
            check(inverse.count(after) == 1, "Unique inverse seam")
            inverse = inverse.replace(after, before, 1)
        prior = Path(proposal["prior_reader"]["path"])
        check(hashlib.sha256(prior.read_bytes()).hexdigest() == proposal["prior_reader"]["sha256"]
              and inverse == prior.read_text(), "Whole V5 reader inverse; only declared new metadata seams")
        reader = load(path, "held_MLP_metadata_reader_source_proof")
        check(reader.COST == proposal["cost"] and reader.COST["metadata_source_bytes"] == 32 * 2**20,
              "Exact CPU46/math1/512MiB/90s/32MiB cost and metadata counter")
        check(reader.PREP == HERE / (PREFIX + "preparation-v1.json"), "Exact NEW PREP namespace")
        old_tree, new_tree = ast.parse(inverse), ast.parse(source)
        for name in ("validate_layer_stats", "earned_F", "source_archive_join", "retained_module"):
            old = next(node for node in old_tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
            new = next(node for node in new_tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
            check(ast.get_source_segment(inverse, old) == ast.get_source_segment(source, new),
                  "Unchanged retained helper: " + name)
        effective = reader.effective_close_source()
        check(inspect.signature(reader.namespace["close"]) == inspect.signature(reader.base.close),
              "Real retained close signature and its original inverse machinery")
        prep = json.loads(reader.PREP.read_text())
        proof_ref = prep["source_check"]["proof"]
        proof_bytes = Path(proof_ref["path"]).read_bytes()
        check(len(proof_bytes) == proof_ref["bytes"] and hashlib.sha256(proof_bytes).hexdigest() == proof_ref["sha256"],
              "Actual pinned NEW worker proof")
        proof = json.loads(proof_bytes)
        check(proof["rendered_training_source_sha256"] == prep["source_check"]["executed_training_source_sha256"]
              == "7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b"
              and proof["candidate_module_source_sha256"] == prep["source_check"]["candidate_module_source_sha256"] == reader.MLP_MODULE_SHA
              and proof["candidate_forward_source_sha256"] == prep["source_check"]["candidate_forward_source_sha256"] == reader.MLP_FORWARD_SHA,
              "Actual proof.rendered/PREP.executed plus two external MLP hashes join")
        proof_keys = {node.slice.value for tree in (ast.parse(effective), new_tree) for node in ast.walk(tree)
                      if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "proof"
                      and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)}
        check(proof_keys <= set(proof), "Every real effective and wrapper proof-key exists in the actual proof schema")
        check("397" not in effective and "INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD" in effective
              and "inner_MLP_checkpoint_bypassed" in effective and "sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py" in effective,
              "Actual source count remains manifest-derived; new controller summary and entry namespace")
        receipt = {"rank": 0, "mode": "candidate", "completed": True, "primary_failure_retained": False,
                   "all_qualification_held": True, "stats": {"installed_MLPs": 60, "MLP_instance_forwards_restored": True,
                   "outer_checkpoints_preserved": True, "original_MLP_arithmetic_preserved": True,
                   "installed_before_original_warmup": True, "candidate_module_source_sha256": reader.MLP_MODULE_SHA,
                   "candidate_forward_source_sha256": reader.MLP_FORWARD_SHA, "expected_private_VJP_calls_per_backward": 700,
                   "expected_total_private_VJP_calls": 1400, "expected_outer_layer_entries": 240, "forward_replay_calls_removed": None}}
        for rank in range(6):
            result = reader.validate_MLP_receipt({**receipt, "rank": rank}, rank)
            check(result["installed_MLPs"] == 60 and result["actual_removed_forward_replay_calls"] is None,
                  "Real receipt helper positive scalar rank" + str(rank))
        for key, value in (("installed_MLPs", 59), ("MLP_instance_forwards_restored", False),
                           ("outer_checkpoints_preserved", False), ("candidate_forward_source_sha256", "0" * 64),
                           ("expected_total_private_VJP_calls", 1399), ("forward_replay_calls_removed", 1)):
            bad = copy.deepcopy(receipt); bad["stats"][key] = value
            try:
                reader.validate_MLP_receipt(bad, 0)
            except ValueError:
                check(True, "Real receipt helper rejects: " + key)
            else:
                raise AssertionError("Invalid receipt passed: " + key)
        for key in ("completed", "primary_failure_retained"):
            bad = {**receipt, key: key == "primary_failure_retained"}
            try:
                reader.validate_MLP_receipt(bad, 0)
            except ValueError:
                check(True, "Real receipt helper rejects: " + key)
            else:
                raise AssertionError("Invalid completed/primary receipt")
        old_argv = sys.argv
        try:
            sys.argv = [str(path)]
            captured = io.StringIO()
            with redirect_stdout(captured):
                reader.main()
            check(json.loads(captured.getvalue()) == {"default_off": True, "framework_imports": 0,
                  "tensor_payload_bytes": 0, "GPU_calls": 0}, "Real main defaults off; no close or payload call")
        finally:
            sys.argv = old_argv
        check(not (set(sys.modules) & {"torch", "triton", "numpy", "transformers", "safetensors", "vllm"}),
              "No framework imports throughout source proof")
        return {"schema": "large_SFT_sharded_inner_MLP_metadata_reader_source_proof_v1", "passed": True,
                "check_count": len(checks), "checks": checks, "CPU_seconds": time.monotonic() - began,
                "source_metadata_open_bytes_upper_bound": reads["bytes"], "whole_prior_reader_inverse_seams": len(proposal["whole_prior_reader_inverse"]),
                "actual_proof_rendered_and_PREP_executed_source_sha256": proof["rendered_training_source_sha256"],
                "actual_runtime_close_executed": False, "registry_archive_rehash": False, "tensor_payload_bytes_read": 0,
                "framework_imports": 0, "GPU_calls": 0, "qualification": reader.QUALIFICATION}
    finally:
        sys.meta_path.remove(blocker)
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "check_count", "CPU_seconds", "source_metadata_open_bytes_upper_bound")}))
