from benchmarks.training_perf import large_sft_subtile_score_delta as candidate


def test_all_head_query_rows_have_one_owned_original_layout_destination():
    for length in (256,212,140,142,157,101,78):
        for tile in (16,32,64,128):
            destinations = []
            for offset in range(0,length,tile):
                count = min(tile,length-offset)
                assert count >= 2
                destinations.extend((row//count)*length+offset+row%count for row in range(8*count))
            assert sorted(destinations) == list(range(8*length))


def test_kernel_inverse_changes_only_input_output_indexing_not_native_arithmetic():
    source = candidate.source()
    assert source.count('__float2bfloat16_rn') == 4
    assert '__fmul_rn(p,__fsub_rn(gradients.val[j],reduced))' in source
    assert 'config.step_input==512 && config.step_output==1' in source
    assert 'query_start+full_length==classes' in source
    assert 'const int destination=(row/query_length)*full_length+offset+row%query_length;' in source
