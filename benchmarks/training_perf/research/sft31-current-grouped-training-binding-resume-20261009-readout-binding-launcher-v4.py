"""Exact inactive-policy declaration adapter; frozen V2 qualification unchanged."""
import hashlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-grouped-training-binding-resume-20261009-readout-'
READER=HERE/(PREFIX+'reader-v2.py')
READER_SHA='e64236793d6f99c7ffdebab07b935b2508a76ebb088177294d5a218cdd67aa64'
POLICY_SCOPE='Retained earned-pilot reuse evidence only; original current cached6 worker argv has no new NLL/quality forwards.'
CURRENT_AP=HERE/'sft31-current-cached6-layout-reuse-resume-20261009-admitted-plan-v1.json'
CURRENT_AP_SHA='7344573326a70d75aa9ea0c8d5ec09feb32b5d638de77a4695edf8a36857fec9'
CURRENT_READOUT=HERE/'sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json'
CURRENT_READOUT_SHA='f0bcbcb27ba2450bacfed509b1e308631ae99ce0eef8176f680061e91cffb67f'


def load_reader():
    if hashlib.sha256(READER.read_bytes()).hexdigest()!=READER_SHA:
        raise ValueError('Exact immutable V2 reader source required')
    spec=importlib.util.spec_from_file_location('pinned_grouped_training_readout_v2',READER)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    original=reader.inherited.first.quality_reference

    def quality_reference(plan):
        current=plan['current_candidate_binding']
        reader.require(current['admitted_plan']==dict(path=str(CURRENT_AP),sha256=CURRENT_AP_SHA)
            and current['qualified_readout']==dict(path=str(CURRENT_READOUT),sha256=CURRENT_READOUT_SHA)
            and reader.sha(CURRENT_AP)==CURRENT_AP_SHA and reader.sha(CURRENT_READOUT)==CURRENT_READOUT_SHA,
            'Exact current qualified AP/readout declaration and actual metadata pins')
        prior=reader.read(CURRENT_AP);earned=reader.read(CURRENT_READOUT)
        reader.require(earned['performance_qualified'] is earned['pilot_quality_reuse']['scoped_reuse_supported'] is True
            and earned['fresh_training_quality_qualified'] is earned['numerical_qualified'] is earned['broader_quality_qualified'] is False
            and earned['operation']['admitted_plan']==str(CURRENT_AP)
            and plan['pilot_quality_reuse']['source']==current['qualified_readout']
            and plan['pilot_quality_reuse']['candidate_not_yet_qualified'] is True,
            'Exact existing earned pilot chain; no fresh or broader quality inferred')
        reader.require(plan['original_quality_policy']=={**prior['original_quality_policy'],
            'active_in_this_experiment':False,'scope':POLICY_SCOPE},
            'Exact original policy plus inactive declared scope only')
        return original({**plan,'original_quality_policy':prior['original_quality_policy']})

    reader.inherited.quality_reference=quality_reference
    reader.BOUND=HERE/(PREFIX+'bound-preparation-v4.json')
    reader.AP=HERE/(PREFIX+'admitted-plan-v4.json')
    reader.RESULT=HERE/(PREFIX+'result-v4.json')
    return reader


def main():
    load_reader().main()


if __name__=='__main__':main()
