"""Focused data-admission, cohort and honest per-GPU chart metrics."""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from queue_screens import collect, render


REFS = {"installed": {"training_gpu_models": ["test GPU"] * 6},
        "gpus": {"test GPU": {"dense_bf16_fp32_acc_tflops": 100.}}}


def job(queue, label, *, profile=False, fail=False, input_hash="input", updates=1, cache="none"):
    directory = queue / "jobs" / label
    (directory / "worker").mkdir(parents=True)
    (directory / "sources").mkdir()
    digest = hashlib.sha256(b"worker").hexdigest()
    (directory / "sources" / digest).write_bytes(b"worker")
    sources = {"/fixture/sft.py": digest}
    row = {"warmup": False, "input_tokens": 10, "peak_reserved_bytes": 128 * 2**20,
           "useful_model_training_flops_estimate": 20e12, "step_seconds": 2.}
    rows = [{**row, "warmup": True, "peak_reserved_bytes": 256 * 2**20}] + [copy.deepcopy(row) for _ in range(updates)]
    result = {"workload": "SFT", "diagnostic_timing": profile, "world_size": 1,
              "uuids": ["GPU-fixture"], "model": "e2b", "model_config_sha256": "config",
              "inputs_sha256": input_hash, "source_sha256": digest, "precision": "BF16",
              "assignment": "original", "trajectory": True, "checkpoint_cache": cache,
              "softmax": "torch", "measurement_scope": {"updates": updates},
              "measured_loop": {"updates": updates, "seconds": 2.*updates,
                                "input_tokens_per_second": 5., "joules": 20.*updates,
                                "estimated_mfu_pct_of_nominal_dense_bf16": 10.},
              "aggregate": [{"batch_index": i} for i in range(updates)],
              "per_rank": [{"rank": 0, "rows": rows,
                            "measured_loop_energy": {"seconds": 2.*updates, "joules": 20.*updates}}]}
    values = {"job.json": {"command": ["/fixture/python", "/fixture/sft.py"], "source_sha256": sources},
              "launch.json": {"started_utc": "2026-10-07T17:00:00+00:00", "gpus": [0],
                              "uuids": result["uuids"], "source_sha256": sources},
              "receipt.json": {"exit_code": 1 if fail else 0, "reason": "gpu_memory_limit" if fail else "completed"},
              "worker/result.json": result}
    for name, value in values.items():
        (directory / name).write_text(json.dumps(value))
    return directory


def test_failed_and_profiled_screens_excluded(tmp_path):
    job(tmp_path, "completed")
    job(tmp_path, "memory_cap", fail=True)
    job(tmp_path, "sft31_profile", profile=True)
    data = collect(tmp_path, REFS)
    assert [r["label"] for r in data["records"]] == ["completed"]
    assert len(data["excluded"]) == 2
    assert data["records"][0]["status"] == "provisional short screen"


def test_rank_metrics_include_waits_and_bandwidth_stays_unmeasured(tmp_path):
    job(tmp_path, "screen", updates=4)
    record = collect(tmp_path, REFS)["records"][0]
    gpu = record["per_gpu"][0]
    assert gpu["input_tokens_per_second"] == 5.
    assert gpu["useful_mfu_pct"] == 10.
    assert gpu["mean_gpu_watts"] == 10.
    assert gpu["peak_reserved_mib"] == 256.
    assert gpu["dram_gb_s"] is record["overall"]["dram_gb_s"] is None
    assert gpu["pcie_gb_s"] is record["overall"]["pcie_gb_s"] is None
    assert "Quality unmeasured" in record["diagnostic"]["scope"]


def test_input_update_protocols_separate_and_cache_is_configuration(tmp_path):
    for name, changes in [("a", {}), ("same", {}), ("input", {"input_hash": "different"}),
                          ("updates", {"updates": 4}), ("cache", {"cache": "mlp_window_capacity"})]:
        job(tmp_path, name, **changes)
    records = {r["label"]: r for r in collect(tmp_path, REFS)["records"]}
    assert records["a"]["cohort_id"] == records["same"]["cohort_id"]
    assert len({r["cohort_id"] for r in records.values()}) == 3
    assert records["a"]["cohort_id"] == records["cache"]["cohort_id"]
    assert "checkpoint mlp_window_capacity" in records["cache"]["configuration"]


def test_worker_source_and_archived_pin_must_match(tmp_path):
    directory = job(tmp_path, "screen")
    path = directory / "worker/result.json"
    data = json.loads(path.read_text())
    data["source_sha256"] = "wrong worker"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Worker identity"):
        collect(tmp_path, REFS)
    data["source_sha256"] = hashlib.sha256(b"worker").hexdigest()
    path.write_text(json.dumps(data))
    (directory / "sources" / data["source_sha256"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="pinned source"):
        collect(tmp_path, REFS)


def test_json_cannot_close_embedded_script():
    html = render({"records": [], "excluded": [], "scope": "</script><script>injected()</script>"})
    assert "</script><script>injected()" not in html
    assert "\\u003c/script\\u003e" in html


def test_fixed_work_mfu_and_native_cache_configurations(tmp_path):
    for name, mode in [("mirror", "mirror"), ("candidate", "gpu_only")]:
        directory = job(tmp_path, name, updates=4)
        path = directory / "worker/result.json"
        data = json.loads(path.read_text())
        data.update(model="31b", trajectory=False, native_prepared_cache=mode)
        del data["measured_loop"]["estimated_mfu_pct_of_nominal_dense_bf16"]
        rank = data["per_rank"][0]
        rank["arithmetic"] = {"useful_model_training_flops_estimate": 20e12}
        for row in rank["rows"]:
            del row["useful_model_training_flops_estimate"]
        path.write_text(json.dumps(data))
    records = {r["label"]: r for r in collect(tmp_path, REFS)["records"]}
    assert records["mirror"]["cohort_id"] == records["candidate"]["cohort_id"]
    assert records["candidate"]["configuration"] == "torch / prepared gpu_only"
    assert records["candidate"]["per_gpu"][0]["useful_mfu_pct"] == 10.
    assert records["candidate"]["overall"]["useful_mfu_pct"] == 10.


def test_heldout_scoring_is_visible_and_separates_fixture_cohorts(tmp_path):
    for name, fixture in [("native", "heldout"), ("candidate", "heldout"), ("other", "other")]:
        directory = job(tmp_path, name)
        path = directory / "worker/result.json"
        data = json.loads(path.read_text())
        data["heldout_quality"] = {"initial": {"inputs_sha256": fixture, "score": {"nll": 4.}},
                                   "update1": {"inputs_sha256": fixture, "score": {"nll": 3.8}}}
        path.write_text(json.dumps(data))
    records = {r["label"]: r for r in collect(tmp_path, REFS)["records"]}
    assert records["native"]["cohort_id"] == records["candidate"]["cohort_id"]
    assert records["native"]["cohort_id"] != records["other"]["cohort_id"]
    assert records["candidate"]["overall"]["heldout_native_nll"] == 3.8
    assert records["candidate"]["status"].startswith("provisional")


def test_embedded_chart_client_parses():
    if not shutil.which("node"):
        pytest.skip("Optional local JavaScript parser unavailable")
    html = render({"records": [], "excluded": [], "scope": "fixture"})
    code = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    result = subprocess.run(["node", "--check"], input=code, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
