"""Fail closed on incomplete, nonfinite or over-budget actual-input evidence."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from inference_adk_qat_query3_screen_adk import check_numerical


@pytest.fixture
def proof():
    path = Path(__file__).parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/query3_actual_inputs_v502_cache/closed_actual_inputs_all_v3_v502_cache.json'
    return json.loads(path.read_text())


def test_completed_actual_input_evidence(proof):
    check_numerical(proof)


@pytest.mark.parametrize('mutation', ['missing_arch', 'duplicate_context', 'hidden_case_failure',
    'nan', 'native_error', 'candidate_native_error', 'quality_promotion', 'graph_words'])
def test_reject_incomplete_or_unqualified_evidence(proof, mutation):
    proof = deepcopy(proof)
    row = proof['per_architecture'][0]
    case = row['numerical_CPU']['cases'][1]
    if mutation == 'missing_arch':
        proof['per_architecture'].pop()
    elif mutation == 'duplicate_context':
        case['context_index'] = 0
    elif mutation == 'hidden_case_failure':
        case['passed'] = False
    elif mutation == 'nan':
        case['errors']['query3']['normalized_RMS_error'] = float('nan')
    elif mutation == 'native_error':
        case['errors']['native']['max_excess_over_reference_RMS'] = .0626
    elif mutation == 'candidate_native_error':
        case['errors']['candidate_to_native']['normalized_RMS_error'] = .015626
    elif mutation == 'quality_promotion':
        row['task_quality_qualified'] = True
    elif mutation == 'graph_words':
        row['numerical_CPU']['own_graph_eager_words_verified'] = False
    with pytest.raises(ValueError):
        check_numerical(proof)
