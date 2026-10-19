import pytest

from inference_adk_qat_mtp_phase_readout import ORDER, readout, admit_capacity


def frame():
    return dict(index=0, failed=False, event_ms=dict(zip(ORDER, (0, 1, 11, 12, 13, 15, 17, 27, 29))),
        has_prefill=False, num_reqs=64, target_full_graph=True,
        draft_path='fused', draft_graph_mode='FULL')


def test_partitions_nonoverlapping_work_and_does_not_add_outer_sample_twice():
    result = readout(dict(frames=[frame()]), 64)
    group = result['groups']['decode_full_batch']
    assert group['milliseconds'] == dict(prepare_ms=1, target_ms=10,
        head_verifier_ms=2, proposer_ms=10, other_ms=6, total_ms=29)
    assert sum(group['phase_percent'].values()) == pytest.approx(100)


def test_probe_frame_is_excluded_and_prefill_is_not_decode_credit():
    probe = frame(); probe['physical_page_probe_excluded'] = True
    prefill = frame(); prefill.update(index=1, has_prefill=True)
    decode = frame(); decode['index'] = 2
    result = readout(dict(frames=[probe, prefill, decode]), 64)
    assert result['excluded_probe_frames'] == [0]
    assert result['groups']['all']['frames'] == 2
    assert result['groups']['decode_full_batch']['frames'] == 1


@pytest.mark.parametrize('change', ['failed', 'missing', 'nonfinite', 'reversed'])
def test_rejects_weak_or_misordered_phase_evidence(change):
    row = frame()
    if change == 'failed': row['failed'] = True
    if change == 'missing': del row['event_ms']['target_begin']
    if change == 'nonfinite': row['event_ms']['head_end'] = float('nan')
    if change == 'reversed': row['event_ms']['propose_begin'] = 14
    with pytest.raises(ValueError):
        readout(dict(frames=[row]), 64)


@pytest.mark.parametrize('maximum,batch,allowed', [(31.39, 64, False), (31.39, 24, True),
    (26, 24, False), (27.6, 24, True), (float('nan'), 24, False)])
def test_native_capacity_admission_preserves_headroom(maximum, batch, allowed):
    if allowed:
        admit_capacity(maximum, batch)
    else:
        with pytest.raises(ValueError):
            admit_capacity(maximum, batch)


def test_a_smaller_observed_batch_cannot_qualify_the_declared_full_batch():
    with pytest.raises(ValueError):
        readout(dict(frames=[frame()]), 65)
