"""CPU dispatch/admission tests; streamed reference remains the tested helper."""
import copy
import hashlib
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_variant_long_oracle_probe as probe
from benchmarks.training_perf import large_sft_long_oracle_probe as original


def receipt():
    metric=dict(finite=True,passed=True,significant_outlier_count=0)
    case=dict(v3_operation_bound_pass=True,outlier_review_required=False,
        comparisons={'candidate':{n:dict(metric) for n in ('Y','gQ','gK','gV')}},
        singleton=dict(finite=True,passed=True,incoming_nonzero=1),zero_incoming_pass=True,
        synthetic_semantics=[dict(length=l,sparse=s,passed=True,metrics={n:dict(metric) for n in ('Y','gQ','gK','gV')}) for l in (13,129) for s in (False,True)])
    return dict(mode='short',source_identities={'identity':1},cases=[dict(case,kind='local'),dict(copy.deepcopy(case),kind='global')])


def test_explicit_variants_and_identical_helper():
    assert {'joined_pack', 'joined_pack1024'} <= set(probe.VARIANTS)
    for name in probe.VARIANTS:
        provider,worker=probe.variant_paths(name)
        assert provider.name=='large_sft_'+name+'_attention.py'
        assert worker.name=='large_sft_'+name+'_probe.py'
    with pytest.raises(ValueError):probe.variant_paths('unknown')
    assert probe.selected_reference is original.selected_reference
    assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() == 'f6415793f9eaed1661e343c0cb9dfab8d47e29d7de0c95635397f395c9f7b716'


def test_clean_same_source_short_admitted():
    assert probe.validate_short(receipt(),{'identity':1})


@pytest.mark.parametrize('failure',['source','zero','singleton','outlier','semantics','coordinate'])
def test_fail_closed_admission(failure):
    item=receipt();c=item['cases'][0]
    if failure=='source':item['source_identities']={}
    elif failure=='zero':c['zero_incoming_pass']=False
    elif failure=='singleton':c['singleton']['incoming_nonzero']=0
    elif failure=='outlier':c['comparisons']['candidate']['gQ']['significant_outlier_count']=1
    elif failure=='semantics':c['synthetic_semantics'].pop()
    else:c['comparisons']['candidate']['gQ']['passed']=False
    with pytest.raises(ValueError):probe.validate_short(item,{'identity':1})
