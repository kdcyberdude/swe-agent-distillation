"""Original five-update loss/norm/heldout gates for audited group2 candidates."""
import argparse
import json
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_optimized_quality_pair as parent
    from . import large_sft_group2_readout as group2
except ImportError:
    import large_sft_optimized_quality_pair as parent
    import large_sft_group2_readout as group2

STORAGE_FIELDS={'graph','activation_storage','inner_MLP_checkpoint'}


def load_job(job):
    proxy=SimpleNamespace(**{**vars(parent.reader),'analyze':group2.analyze})
    function=FunctionType(parent.load_job.__code__,{**vars(parent),'reader':proxy},'load_job')
    return function(job)


def compare(control,candidate):
    old=control['plan']['source_sha256'];new=candidate['plan']['source_sha256']
    parent.quality.require(all(new.get(p)==d for p,d in old.items()),'Original control dependency/evidence changed')
    a,b=control['plan']['operation'],candidate['plan']['operation']
    parent.quality.require({k:v for k,v in a.items() if k not in STORAGE_FIELDS}==
        {k:v for k,v in b.items() if k not in STORAGE_FIELDS},'Objective differs beyond explicit checkpoint/storage metadata')
    parent.quality.require(control['plan']['attention']==candidate['plan']['attention']=='native_pack'
        and control['plan'].get('optimization') is None and candidate['plan']['group_size']==2
        and candidate['plan']['root_boundary_cpu'] is True and candidate['plan']['head_offload_4090'] is False,
        'Explicit group2 candidate and unchanged native control required')
    own=str(Path(__file__).resolve())
    parent.quality.require(new.get(own)==parent.reader.sha(own),'Prelaunch group2 quality-reader pin required')
    aligned={**control,'plan':{**control['plan'],'source_sha256':new,'operation':b}}
    report=parent.compare(aligned,candidate)
    report.update(unchanged_control_source_verified=True,control_reused_without_GPU_rerun=True,
        checkpoint_storage_metadata_changes={k:dict(control=a.get(k),candidate=b.get(k)) for k in STORAGE_FIELDS},
        candidate_only_source_sha256={p:d for p,d in new.items() if p not in old},
        source_scope='All native control dependencies/evidence unchanged. Candidate-only files and declared storage/checkpoint metadata aligned; original five-update loss/norm/nonzero/native-heldout thresholds unchanged.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();assert not args.output.exists()
    report=compare(parent.load_job(args.control),load_job(args.candidate))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:report[k] for k in ('bounded_five_update_quality_passed','heldout','control_nll','candidate_nll')})
    raise SystemExit(0 if report['bounded_five_update_quality_passed'] else 1)
