"""Regress launch ownership and reproduce the retained parent trace totals."""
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
            a,b = row['MLP'][phase],reference['MLP'][phase]
            assert a['frames']==b['frames'] and a['count']==b['count']
            for metric in ('union_ms','summed_ms'):assert abs(a[metric]-b[metric])<1e-6
        comparisons.append(dict(device=row['device'],all_activity_totals_match=True,all_MLP_phase_totals_match=True))
    (output/'parent-summary.json').write_text(json.dumps(actual,indent=2)+'\n')
    (output/'result.json').write_text(json.dumps(dict(passed=True,pytest_exit_code=0,ranks=comparisons,
        evidence_sha256=actual['evidence_sha256'],scope='New API-thread launch ownership exactly reproduces retained parent all-activity and enclosing MLP phase counts/sums/unions on all six GPUs. Synthetic nested-operator labels, outside-scope GPU overlap, duplicate and crossing boundaries tested. No GPU rerun, new shapes or performance claim.'),indent=2)+'\n')
    print(json.dumps(dict(passed=True,devices=6,parent_totals_reproduced=True)))
