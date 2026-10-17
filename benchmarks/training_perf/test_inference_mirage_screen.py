import json

import pytest

from benchmarks.training_perf.inference_mirage_screen import baseline_ready


def test_failed_baseline_blocks_candidate_gpu_work(tmp_path):
    (tmp_path / "receipt.json").write_text(json.dumps({"exit_code": 1, "reason": "completed"}))
    with pytest.raises(ValueError, match="successful stock baseline"):
        baseline_ready(tmp_path)


def test_missing_model_samples_block_candidate_gpu_work(tmp_path):
    (tmp_path / "receipt.json").write_text(json.dumps({"exit_code": 0, "reason": "completed"}))
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "completion.json").write_text('{"failed": []}')
    with pytest.raises(ValueError, match="Missing baseline evidence"):
        baseline_ready(tmp_path)


def test_partial_audit_blocks_candidate_gpu_work(tmp_path):
    (tmp_path / "receipt.json").write_text('{"exit_code": -15, "reason": "completed"}')
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"timing_complete": True, "timing_samples": 63,
                                "quality_cohorts": 7, "files": {}}))
    with pytest.raises(ValueError, match="Missing baseline evidence"):
        baseline_ready(tmp_path, audit)
