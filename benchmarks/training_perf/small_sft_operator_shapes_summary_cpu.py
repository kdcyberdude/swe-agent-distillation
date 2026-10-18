"""Regress enclosures, reproduce legacy totals and conserve recovered inner kernels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import small_sft_operator_shapes_summary as summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    expected = json.loads((artifacts/'operator_shapes_parent_reports_v1.json').read_text())['files']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in expected.items())
    command = ['/home/kd/.local/bin/uv','run','--no-project','--python',str(root/'benchmarks/.venv/bin/python'),
        '--with','pytest','python','-m','pytest','-q',str(root/'benchmarks/training_perf/test_small_sft_operator_shapes_summary.py'),
        '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')]
    result = subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=root,
        env=dict(os.environ,PYTHONPATH=str(root/'benchmarks/training_perf')+os.pathsep+str(root)))
    (output/'pytest.stdout').write_text(result.stdout)
    (output/'pytest.stderr').write_text(result.stderr)
    assert result.returncode==0,result.stdout[-3000:]+result.stderr[-3000:]
    actual = summary.summarize(artifacts/'compressed-MLP-scratch-nsys-stats-v1')
    assert actual['evidence_sha256']==expected
    previous = json.loads((artifacts/'compressed_MLP_scratch_nsys_summary_v1.json').read_text())
    assert previous['passed'] and len(actual['rows'])==len(previous['rows'])==6
    comparisons = []
    for row,reference in zip(actual['rows'],previous['rows']):
        assert row['device']==reference['device']
        for key in ('local_GPU',):
            assert row[key]['count']==reference[key]['count']
            for metric in ('union_ms','summed_ms'):assert abs(row[key][metric]-reference[key][metric])<1e-6
        for phase in ('forward/own','forward/peer','backward/own','backward/peer'):
            a,b = row['legacy_MLP'][phase],reference['MLP'][phase]
            assert a['frames']==b['frames'] and a['count']==b['count']
            for metric in ('union_ms','summed_ms'):assert abs(a.get(metric,0)-b.get(metric,0))<1e-6
            full,extra = row['MLP'][phase],row['recovered_nested_MLP'][phase]
            assert full['frames']==a['frames'] and full['count']==a['count']+extra['count']
            assert abs(full.get('summed_ms',0)-a.get('summed_ms',0)-extra.get('summed_ms',0))<1e-6
        comparisons.append(dict(device=row['device'],all_activity_totals_match=True,
            legacy_MLP_phase_totals_match=True,enclosing_MLP_partition_verified=True,recovered_nested_MLP=row['recovered_nested_MLP']))
    (output/'parent-summary.json').write_text(json.dumps(actual,indent=2)+'\n')
    (output/'result.json').write_text(json.dumps(dict(passed=True,pytest_exit_code=0,ranks=comparisons,
        evidence_sha256=actual['evidence_sha256'],scope='All GPU activity and original labelled MLP subset counts/sums/unions match exactly on all six GPUs. API enclosures additionally recover nested CUB/operator launches, proved disjoint from the legacy subset and conserved in full-enclosure counts/sums. Synthetic nested labels, GPU-only overlap, duplicates, boundaries and legacy-prefix containment tested. Original v1 failure retained; no GPU rerun or performance claim.'),indent=2)+'\n')
    print(json.dumps(dict(passed=True,devices=6,parent_totals_reproduced=True)))
