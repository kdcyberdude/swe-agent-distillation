from benchmarks.training_perf import large_sft_local_query_rows_probe as candidate


def test_query_rows_cover_natural_tail_and_leave_KV_schedule_unchanged():
    total=32212
    for rows in candidate.ROWS:
        for index in (0,1):
            m,(blocks,heads)=candidate.geometry(total,index,rows)
            assert m==rows and (blocks-1)*m<total<=blocks*m and heads==32
        assert candidate.geometry(total,2,rows)==(16,((total+31)//32,16))
