"""Unchanged five-update quality gates with audited activation-storage changes."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_optimized_quality_pair as parent
except ImportError:
    import large_sft_optimized_quality_pair as parent

STORAGE_FIELDS={'graph','activation_storage'}


def compare(control,candidate):
    old=control['plan']['source_sha256'];new=candidate['plan']['source_sha256']
    parent.quality.require(all(new.get(path)==digest for path,digest in old.items()),
        'Original control dependency or evidence digest changed')
    a,b=control['plan']['operation'],candidate['plan']['operation']
    parent.quality.require({k:v for k,v in a.items() if k not in STORAGE_FIELDS} ==
                           {k:v for k,v in b.items() if k not in STORAGE_FIELDS},
        'Objective differs beyond explicit activation-storage metadata')
    parent.quality.require(control['plan']['attention']==candidate['plan']['attention']=='native_pack'
        and control['plan'].get('optimization') is None
        and candidate['plan']['forward_provider'] in ('fused_local_vjp','fused_local_global512','fused_global_vjp')
        and candidate['plan']['root_boundary_cpu'] is True
        and candidate['plan']['head_offload_4090'] is True,
        'Unchanged native control and explicit candidate required')
    own=str(Path(__file__).resolve())
    parent.quality.require(new.get(own)==parent.reader.sha(own),'Prelaunch candidate reader pin required')
    aligned={**control,'plan':{**control['plan'],'source_sha256':new,'operation':b}}
    report=parent.compare(aligned,candidate)
    report.update(unchanged_control_source_verified=True,
        activation_storage_metadata_changes={k:dict(control=a.get(k),candidate=b.get(k)) for k in STORAGE_FIELDS},
        candidate_only_source_sha256={p:d for p,d in new.items() if p not in old},
        control_reused_without_GPU_rerun=True,
        source_scope='All control dependency/evidence pins unchanged. Only candidate-only source pins and graph/storage metadata aligned; five-update loss/norm/nonzero/heldout gates unchanged.')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists()
    report=compare(parent.load_job(args.control),parent.load_job(args.candidate))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:report[k] for k in ('bounded_five_update_quality_passed','heldout','control_nll','candidate_nll')})
    raise SystemExit(0 if report['bounded_five_update_quality_passed'] else 1)


if __name__=='__main__':main()
