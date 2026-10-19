from benchmarks.training_perf import large_sft_pipeline_schedule_screen as candidate


def test_two_stage_two_document_forward_backward_dependencies_and_bubbles():
    costs=[[(1,1),(1,1)],[(1,1),(1,1)]]
    result=candidate.simulate([0,1],costs,[candidate.TOKENS[2]]*2,float('inf'))
    assert result['task_count']==8 and result['estimated_seconds']==6
    by_task={tuple(row['task']):row for row in result['trace']}
    for doc in range(2):
        assert by_task['F',doc,1]['start']>=by_task['F',doc,0]['stop']
        assert by_task['B',doc,1]['start']>=by_task['F',doc,1]['stop']
        assert by_task['B',doc,0]['start']>=by_task['B',doc,1]['stop']


def test_transfer_accounting_and_single_GPU_serialization():
    costs=[[(1,1),(1,1)],[(1,1),(1,1)]];tokens=[candidate.TOKENS[2]]*2
    local=candidate.simulate([0,0],costs,tokens,1)
    remote=candidate.simulate([0,1],costs,tokens,1)
    assert local['estimated_seconds']==8 and local['transfer_bytes']==0
    assert remote['transfer_bytes']==4*tokens[0]*5376*2
    assert remote['estimated_seconds']>6


def test_all_policies_complete_identical_work_without_violating_GPU_exclusivity():
    costs=[[(1,2)]*6,[(2,1)]*6]
    for policy in ('backward_oldest','backward_breadth','forward_breadth','critical_path'):
        result=candidate.simulate([0,1,0,1,0,1],costs,[candidate.TOKENS[2]]*3,10,policy)
        assert result['task_count']==36 and sum(result['per_GPU_compute_seconds'])==54
        assert len({tuple(x['task']) for x in result['trace']})==36
