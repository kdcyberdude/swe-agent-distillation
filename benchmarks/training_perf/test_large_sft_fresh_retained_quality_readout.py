from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_retained_quality_readout as reader


def pair():
    common=dict(checkpoint_identity={'sha':'base'},operation={'global_target_tokens':2027},quality_fixture={'sha':'heldout'},
        GPU_UUIDs=list(range(6)),expected_checkpoint_layer_scalar_sha256='scalar',inputs='train',
        source_sha256={'train':'masked',str(reader.base.HERE/'large_sft_quality.py'):'native-scorer'})
    native=dict(passed=True,closed_original_native_control_complete=True,seed=7,updates=2,initial_adapter_sha256='initial',
        score=dict(nll=3.,per_repo={'repo':dict(target_tokens=2850,nll_sum=8550.)}))
    candidate=dict(plan=dict(**deepcopy(common),evaluation_seed=7,retained_state={'completed_measured_updates':2}),
        native_plan=dict(**deepcopy(common),seed=7),pilot_plan=dict(**deepcopy(common),updates=2),
        pilot_initial_adapter_sha256='initial',score=dict(nll=3.001,per_repo={'repo':dict(target_tokens=2850,nll_sum=8552.85)}))
    return native,candidate


def test_matched_short_endpoint_keeps_fixed_margin_and_separate_longer_gate():
    native,candidate=pair();result=reader.compare(native,candidate)
    assert result['short_heldout_endpoint_passed'] and not result['training_quality_qualified'] and not result['MFU_qualified']
    candidate['score']=dict(nll=3.02,per_repo={'repo':dict(target_tokens=2850,nll_sum=8607.)})
    assert not reader.compare(native,candidate)['short_heldout_endpoint_passed']


@pytest.mark.parametrize('change',('initial','update','mask','scorer','seed','fixture'))
def test_mismatched_endpoint_cannot_enter_heldout_bootstrap(change):
    native,candidate=pair()
    if change=='initial':candidate['pilot_initial_adapter_sha256']='wrong'
    if change=='update':candidate['pilot_plan']['updates']=3
    if change=='mask':candidate['pilot_plan']['source_sha256']['train']='wrong'
    if change=='scorer':candidate['native_plan']['source_sha256'][str(reader.base.HERE/'large_sft_quality.py')]='wrong'
    if change=='seed':candidate['native_plan']['seed']=11
    if change=='fixture':candidate['native_plan']['quality_fixture']={'sha':'wrong'}
    with pytest.raises(AssertionError):reader.compare(native,candidate)
