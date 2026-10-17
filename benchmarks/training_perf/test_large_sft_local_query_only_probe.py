from benchmarks.training_perf import large_sft_local_query_only_probe as candidate


def test_statistics_and_KV_keep_original_geometry_for_every_query_variant():
    for rows in (16,32,64):
        assert candidate.geometry(32212,0,rows)==(16,(2014,32))
        assert candidate.geometry(32212,2,rows)==(16,(1007,16))
        assert candidate.geometry(32212,1,rows)==candidate.parent.geometry(32212,1,rows)
