from copy import deepcopy
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_group2_quality_pair as candidate


def fixture():
    plan=dict(source_sha256={'original':'a'},operation=dict(graph=False,activation_storage='gpu',
        inner_MLP_checkpoint=True,learning_rate=1e-5,minimum_training_seconds=0),
        attention='native_pack',optimization=None)
    trial=deepcopy(plan)
    trial.update(optimization='mlp_reuse_norm_vjp',group_size=2,root_boundary_cpu=True,head_offload_4090=False)
    trial['source_sha256'][str(Path(candidate.__file__).resolve())]=candidate.parent.reader.sha(candidate.__file__)
    trial['operation'].update(graph='two_decoder_graphs',activation_storage='CPU_roots',inner_MLP_checkpoint='native_tiled_VJP')
    return dict(plan=plan),dict(plan=trial)


def test_group2_metadata_alignment_keeps_failed_original_gate_failed(monkeypatch):
    control,trial=fixture();seen=[]
    monkeypatch.setattr(candidate.parent,'compare',lambda a,b:seen.append((a,b)) or dict(bounded_five_update_quality_passed=False))
    report=candidate.compare(control,trial)
    assert report['bounded_five_update_quality_passed'] is False
    assert seen[0][0]['plan']['source_sha256']==seen[0][1]['plan']['source_sha256']
    assert seen[0][0]['plan']['operation']==seen[0][1]['plan']['operation']
    assert control['plan']['operation']['inner_MLP_checkpoint'] is True


@pytest.mark.parametrize('fault',['learning_rate','control_source','head'])
def test_group2_audit_rejects_unrelated_identity_or_configuration_change(fault):
    control,trial=fixture()
    if fault=='learning_rate':trial['plan']['operation']['learning_rate']=2e-5
    elif fault=='control_source':trial['plan']['source_sha256']['original']='b'
    else:trial['plan']['head_offload_4090']=True
    with pytest.raises(ValueError):candidate.compare(control,trial)
