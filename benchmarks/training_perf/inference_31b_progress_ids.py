"""Exact single-choice ID conventions from the pinned native vLLM frontend."""
import re


def request_for_response(response_id,request_ids):
    if not isinstance(response_id,str):raise ValueError('Missing native API response ID')
    if response_id.startswith('chatcmpl-'):prefix=response_id+'-'
    elif response_id.startswith('cmpl-'):prefix=response_id+'-0-'
    else:raise ValueError('Unreviewed API response ID convention')
    matches=[request_id for request_id in request_ids if re.fullmatch(re.escape(prefix)+'[0-9a-f]{8}',request_id)]
    if len(matches)!=1:raise ValueError('Native response ID has missing or ambiguous engine correspondence')
    return matches[0]
