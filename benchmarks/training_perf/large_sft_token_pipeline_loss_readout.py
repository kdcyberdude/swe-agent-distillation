"""Retain the complete pilot audit and require native masked-loss agreement.

The last pipeline rank holds all six document contributions to the original
2027-target global mean. Check each contribution so cancellation cannot hide
a changed mask or denominator. This adds no model arithmetic or MFU credit.
"""
import argparse
import json
import math
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_token_pipeline_readout as parent
except ImportError:
    import large_sft_token_pipeline_readout as parent


def validate_results(plan,results):
    report=parent.validate_results(plan,results)
    assert plan['reference_loss_relative_tolerance']==.05
    expected=plan['reference_global_loss_contributions']
    assert len(expected)==3 and all(len(row)==6 for row in expected)
    errors=[]
    for repetition,row in enumerate(results[5]['rows']):
        for actual,reference in zip(row['global_loss_contributions'],expected[repetition]):
            assert math.isfinite(actual) and math.isfinite(reference) and reference>0
            error=abs(actual-reference)/reference;errors.append(error)
            assert error<=.05,'Native masked document-loss5percent gate'
    return {**report,'all18_native_masked_document_losses_within5percent':True,
        'maximum_masked_loss_relative_error':max(errors)}


def readout(directory):
    job=parent.base.read(directory/'job.json')
    plan=parent.base.read(job['command'][job['command'].index('--plan')+1])
    records=plan['reference_loss_rank_records'];assert len(records)==6
    references=[]
    for rank,record in enumerate(records):
        assert parent.base.sha(record['path'])==record['sha256']
        source=parent.base.read(record['path']);assert source['rank']==rank and len(source['rows'])==3
        references.append([row['global_loss_contribution'] for row in source['rows']])
    assert [list(row) for row in zip(*references)]==plan['reference_global_loss_contributions']
    audit=FunctionType(parent.readout.__code__,{**vars(parent),'validate_results':validate_results},'readout')
    report=audit(directory)
    report.update(schema='large_sft_token_pipeline_loss_gated_pilot_readout_v1',reference_loss_rank_records=records)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.write_text(json.dumps(readout(args.job_directory.resolve()),indent=2)+'\n')
