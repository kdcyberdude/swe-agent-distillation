import copy
import json
from pathlib import Path

import pytest

from audit_MTP4_cache_control import decide


@pytest.mark.parametrize('fault', [None, 'weak_logprob', 'chosen_token', 'cache_not_retained'])
def test_original_thresholds_reject_unstable_or_uncontrolled_cold_comparisons(fault):
    here = Path(__file__).parent
    def source(name):
        audit = json.loads((here/name).read_text())
        rows = list(map(json.loads, (Path(audit['run'])/'mtp_bootstrap/responses.jsonl').read_text().splitlines()))
        return dict(initialization_and_native_MTP_proof_qualified=audit['initialization_and_native_MTP_proof_qualified'],
            native_correct_candidate_incorrect=audit['native_correct_candidate_incorrect'],
            raw_first_responses=rows, independent_cached_choices_retained=True)
    a = source('MTP4_native_closed_audit_v2.json')
    b = source('MTP4_isolated_history_closed_audit_v2.json')
    phases = copy.deepcopy(dict(A1=a, B=b, A2=a))
    if fault == 'weak_logprob':
        values = phases['A2']['raw_first_responses'][0]['reply']['choices'][0]['logprobs']['top_logprobs'][0]
        values[next(iter(values))] += .015625
    elif fault == 'chosen_token':
        phases['A2']['raw_first_responses'][0]['reply']['choices'][0]['token_ids'][0] += 1
    elif fault == 'cache_not_retained':
        phases['B']['independent_cached_choices_retained'] = False
    assert decide(phases, a['raw_first_responses'], b['raw_first_responses'])['controlled_cache_effect_qualified'] == (fault is None)
