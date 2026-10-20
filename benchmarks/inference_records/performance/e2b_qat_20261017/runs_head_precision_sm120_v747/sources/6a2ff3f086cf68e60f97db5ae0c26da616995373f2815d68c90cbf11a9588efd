import copy
import hashlib
import json

import pytest

from inference_adk_qat_mtp_compatibility import worker
from inference_adk_qat_mtp_positions_witness import active_view, worker as observed_worker
from inference_adk_qat_spec_witness import reconcile
from test_inference_adk_qat_spec_witness import evidence


def raw_evidence(evidence):
    directory, ledger, responses, rows = evidence
    rows = copy.deepcopy(rows)
    rows[0].update(speculation='mtp2', source_sha256='scheduler',
        committed_position_source_sha256='committed', storage='preallocated_MAP_SHARED_JSONL')
    rows[1].update(start_ns=10, end_ns=20)
    raw = directory/'raw'
    raw.mkdir()
    content = b''.join((json.dumps(row)+'   \n').encode() for row in rows)
    content += b'{"type":"step","start_ns":0,"end_ns":0}    \n'*3
    return directory, raw, ledger, responses, rows, content


def test_preallocated_view_preserves_bytes_and_canonical_reconciliation(evidence):
    directory, raw, ledger, responses, _, content = raw_evidence(evidence)
    path = raw/'rank0.jsonl'
    path.write_bytes(content)
    retained = active_view(raw, directory/'active', 'scheduler', 'committed')
    assert retained['raw_sha256'] == hashlib.sha256(content).hexdigest()
    assert retained['active_steps'] == 1 and retained['unused_zero_interval_records'] == 3
    assert path.read_bytes() == content
    assert (directory/'active/rank0.jsonl').read_bytes() == content[:content.index(b'{"type":"step","start_ns":0')]
    assert reconcile(directory/'active', responses, ledger)['generated_tokens'] == 130


@pytest.mark.parametrize('change', ['header', 'zero_work_fields', 'incomplete_interval', 'active_after_unused'])
def test_invalid_native_ledger_is_rejected(evidence, change):
    directory, raw, _, _, rows, _ = raw_evidence(evidence)
    rows[1].update(start_ns=10, end_ns=20)
    unused = dict(type='step', start_ns=0, end_ns=0)
    if change == 'header': rows[0]['source_sha256'] = 'other'
    elif change == 'zero_work_fields': rows.append(dict(unused, queries=4))
    elif change == 'incomplete_interval': rows[1]['end_ns'] = 0
    else: rows.insert(1, unused)
    (raw/'rank0.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError):
        active_view(raw, directory/'active', 'scheduler', 'committed')


def test_unrecognized_scheduler_is_rejected_before_model_or_input_reads(tmp_path):
    with pytest.raises(ValueError, match='separately guarded'):
        worker(tmp_path, tmp_path, tmp_path/'output', scheduler_cls='unrelated.Scheduler')


def test_mtp4_active_view_requires_its_own_header_and_preserves_bytes(evidence):
    directory, raw, ledger, responses, rows, _ = raw_evidence(evidence)
    rows[0]['speculation'] = 'mtp4'
    content = ''.join(json.dumps(row)+'   \n' for row in rows).encode()
    (raw/'rank0.jsonl').write_bytes(content)
    retained = active_view(raw, directory/'active', 'scheduler', 'committed', draft_tokens=4)
    assert retained['raw_sha256'] == hashlib.sha256(content).hexdigest()
    assert (directory/'active/rank0.jsonl').read_bytes() == content
    assert reconcile(directory/'active', responses, ledger)['generated_tokens'] == 130
    with pytest.raises(ValueError):
        active_view(raw, directory/'wrong_depth', 'scheduler', 'committed')


def test_unplanned_MTP_depth_is_rejected_before_model_or_input_reads(tmp_path):
    for check in (worker, observed_worker):
        with pytest.raises(ValueError, match='two or four'):
            check(tmp_path, tmp_path, tmp_path/'output', draft_tokens=3)
