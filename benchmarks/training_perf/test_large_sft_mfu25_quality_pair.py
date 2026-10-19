from copy import deepcopy
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_mfu25_quality_pair as candidate


def fixture():
    original=dict(source_sha256={'control.py':'a'},operation=dict(graph=False,
        activation_storage='gpu',learning_rate=1e-5,minimum_training_seconds=0),
        attention='native_pack',optimization=None)
    plan=deepcopy(original)
    plan.update(optimization='mlp_reuse_norm_vjp',forward_provider='fused_local_vjp',
        root_boundary_cpu=True,head_offload_4090=True)
    plan['source_sha256'][str(Path(candidate.__file__).resolve())]=candidate.parent.reader.sha(candidate.__file__)
    plan['operation'].update(graph='saved_graphs',activation_storage='pinned_CPU_roots')
    return dict(plan=original),dict(plan=plan)


def test_storage_audit_calls_original_quality_gates(monkeypatch):
    control,trial=fixture();seen=[]
    monkeypatch.setattr(candidate.parent,'compare',lambda a,b:seen.append((a,b)) or {'bounded_five_update_quality_passed':False})
    report=candidate.compare(control,trial)
    assert report['bounded_five_update_quality_passed'] is False
    assert seen[0][0]['plan']['operation']==seen[0][1]['plan']['operation']
    assert seen[0][0]['plan']['source_sha256']==seen[0][1]['plan']['source_sha256']
    assert control['plan']['operation']['graph'] is False


@pytest.mark.parametrize('field',['learning_rate','source_sha256'])
def test_unrelated_identity_changes_are_rejected(field):
    control,trial=fixture()
    if field=='learning_rate':trial['plan']['operation'][field]=2e-5
    else:trial['plan'][field]['control.py']='b'
    with pytest.raises(ValueError):candidate.compare(control,trial)
