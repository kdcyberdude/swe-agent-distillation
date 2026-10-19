"""Reuse the unchanged five-update native control for an added norm candidate."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_optimized_quality_pair as parent
except ImportError:
    import large_sft_optimized_quality_pair as parent


def compare(control, candidate):
    old = control['plan']['source_sha256']
    new = candidate['plan']['source_sha256']
    parent.quality.require(all(new.get(path) == digest for path,digest in old.items()),
        'Original control dependency or evidence digest changed')
    parent.quality.require(candidate['plan'].get('norm_native_reductions') is True
        and control['plan']['attention'] == candidate['plan']['attention'] == 'native_pack'
        and control['plan'].get('optimization') is None, 'Original native control and explicit norm fix required')
    # New candidate-only files cannot affect the already-run native control.
    # Every dependency/evidence pin of that control must still match exactly.
    aligned = {**control,'plan':{**control['plan'],'source_sha256':new}}
    report = parent.compare(aligned,candidate)
    report.update(unchanged_control_source_verified=True,
        candidate_only_source_sha256={path:digest for path,digest in new.items() if path not in old},
        control_reused_without_GPU_rerun=True,
        source_scope='Every original control dependency/evidence digest preserved; additional norm-candidate files pinned separately.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = compare(parent.load_job(args.control),parent.load_job(args.candidate))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(dict(bounded_five_update_quality_passed=report['bounded_five_update_quality_passed'],heldout=report['heldout']))
    raise SystemExit(0 if report['bounded_five_update_quality_passed'] else 1)


if __name__ == '__main__':
    main()
