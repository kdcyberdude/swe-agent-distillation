from benchmarks.training_perf import large_sft_heterogeneous_accounting as accounting


def test_unequal_actual_documents_conserve_global_work_and_credit_executing_gpu():
    lengths = [32140,32101,32212,32142,32078,32157]
    original = [{layer:[10**14+rank,10**14+2*rank] for layer in range(60)} for rank in range(6)]
    results = [accounting.redistribute(work,rank,lengths) for rank,work in enumerate(original)]
    for sender,helper in accounting.PAIRS:
        expected = 8*8*512*sum(range(1,lengths[sender]+1))
        for layer in range(60):
            assert sum(results[rank][layer][1] for rank in (sender,helper)) == sum(
                original[rank][layer][1] for rank in (sender,helper))
            for rank in (sender,helper):
                assert results[rank][layer][0] == original[rank][layer][0]
                assert results[rank][layer][1]-original[rank][layer][1] == (
                    (-expected if rank == sender else expected) if layer%6 == 5 else 0)
    assert all(work[59][1] == 10**14+2*rank for rank,work in enumerate(original))


def test_transferred_work_is_exact_quarter_of_original_global_attention_vjp():
    for length in (1,13,32212,32768):
        all_heads = 8*32*512*(length*(length+1)//2)
        assert 4*accounting.transferred_global_vjp_flops(length) == all_heads
