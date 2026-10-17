import json

from benchmarks.training_perf.inference_bench import aggregate_replicas
from benchmarks.training_perf.inference_chunk import cluster_medians


def test_chunk_report_consumes_the_actual_replica_aggregate_format(tmp_path):
    directories = [tmp_path / str(i) for i in range(6)]
    for i, directory in enumerate(directories):
        directory.mkdir()
        for name, output in (("short", 128), ("batch", 768), ("long", 128)):
            for repeat in range(3):
                (directory / f"{name}.{repeat}.json").write_text(json.dumps({
                    "started_monotonic": 10., "finished_monotonic": 12. + i,
                    "output_tokens": output}))
    assert cluster_medians(aggregate_replicas(directories)) == {
        "short": 768 / 7, "batch": 4608 / 7, "long": 768 / 7}
