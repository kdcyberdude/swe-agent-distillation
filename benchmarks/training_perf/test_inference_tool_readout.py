import json
import pytest

from benchmarks.training_perf.inference_tool_readout import readout


def test_replay_report_separates_generated_work_and_refuses_incomplete_control(tmp_path):
    def write(path, value):
        path.write_text(json.dumps(value))
    write(tmp_path / "receipt.json", {"exit_code": 0})
    output = tmp_path / "worker"
    output.mkdir()
    write(output / "completion.json", {"completed": True, "requests": 54, "model": "large"})
    rows = [dict(policy=p, turn=t, fleet_wall_seconds=2 if p == "warm" else 3,
                 prompt_tokens=100, cached_tokens=80 if p == "warm" and t else 0,
                 generated_tokens=50 if p == "warm" else 70, preemptions=0,
                 ttft_seconds=[.1 if p == "warm" else .5], output_limited=0)
            for p in ("cold_before", "warm", "cold_after") for t in range(3)]
    write(output / "fleet.json", rows)
    (output / "engine0.log").write_text("log")
    (output / "engine0").mkdir()
    write(output / "engine0/diagnostics.json", [dict(policy=p, turn=t,
        pairs=[dict(token_ids_identical=p == "cold_after")])
        for p in ("warm", "cold_after") for t in range(3)])
    result = readout(tmp_path)
    assert result["summaries"]["warm"]["generated_tokens"] == 150
    assert result["summaries"]["cold_before"]["generated_tokens"] == 210
    assert result["turns"][1]["warm_cached_fraction"] == .8
    assert result["exact_output_diagnostics"]["engine0"]["cold_after"]["identical"] == 3
    rows.pop()
    write(output / "fleet.json", rows)
    with pytest.raises(ValueError, match="Every cache policy"):
        readout(tmp_path)
    write(tmp_path / "receipt.json", {"exit_code": 1})
    with pytest.raises(ValueError, match="failed replay"):
        readout(tmp_path)
