from copy import deepcopy
import json
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_group2_mount_quality_pair as candidate


@pytest.mark.parametrize('fault', [None, 'inode', 'header', 'observed_stat', 'source'])
def test_mount_alignment_preserves_failed_quality_gate_and_rejects_identity_changes(tmp_path, monkeypatch, fault):
    old = dict(path='weights', stat=[1, 2, 3, 4], header_sha256='same', scope='original', bytes=3)
    new = {**old, 'stat': [9, 2, 3, 4], 'scope': 'reboot'}
    receipt = dict(control_identity=old, current_identity=deepcopy(new), observed_stat=list(new['stat']),
        observed_header_sha256='same', boot_id='boot')
    if fault == 'inode': new['stat'][1] = 5
    if fault == 'header': new['header_sha256'] = 'different'
    if fault == 'observed_stat': receipt['observed_stat'][0] = 10
    path = tmp_path / 'mount.json';path.write_text(json.dumps(receipt))
    sha = candidate.parent.parent.reader.sha
    record = dict(path=str(path), sha256=sha(path))
    pins = {str(path): sha(path), str(Path(candidate.__file__).resolve()): sha(candidate.__file__)}
    if fault == 'source': pins[str(path)] = 'different'
    control = dict(plan=dict(checkpoint_identity=old))
    trial = dict(plan=dict(checkpoint_identity=new, checkpoint_mount_refresh=record, source_sha256=pins))
    def compare(a, b):
        assert a['plan']['checkpoint_identity'] == b['plan']['checkpoint_identity']
        return dict(bounded_five_update_quality_passed=False)
    monkeypatch.setattr(candidate.parent, 'compare', compare)
    if fault:
        with pytest.raises(ValueError):candidate.compare(control, trial)
    else:
        assert candidate.compare(control, trial)['bounded_five_update_quality_passed'] is False
        assert control['plan']['checkpoint_identity']['stat'][0] == 1
