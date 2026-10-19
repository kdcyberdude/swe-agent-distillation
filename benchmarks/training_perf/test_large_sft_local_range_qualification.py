from benchmarks.training_perf import large_sft_local_range_qualification as worker


def test_decoder_bootstrap_only_tightens_the_4090_cap():
    from benchmarks.training_perf import large_sft_shared_local_stage_probe as parent
    source=worker.bootstrap_source()
    restored=source.replace('cap=(28 if card==5 else 22)*2**30','cap=(28 if card==5 else 23)*2**30',1)
    assert restored==parent.source()
    assert '_two_documents({**globals(),**locals()})' in source
