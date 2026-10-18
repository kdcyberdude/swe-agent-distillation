"""Finish the same cost replay after correcting only JSON tuple representation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    root = Path(__file__).resolve().parents[2]
    helpers = root/'benchmarks/training_perf'
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    job = root/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-operator-shapes-costs-CPU-20261018-v1'
    receipt = json.loads((job/'receipt.json').read_text())
    assert receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
    pins = json.loads((job/'job.json').read_text())['source_sha256']
    for digest in pins.values():
        assert hashlib.sha256((job/'sources'/digest).read_bytes()).hexdigest()==digest
    path = helpers/'small_sft_operator_shapes_costs.py'
    old = (job/'sources'/pins[str(path)]).read_text()
    before = "            assert row[key]==old[key],(row['device'],key)"
    after = "            value = list(row[key]) if key=='window_ns' else row[key]\n            assert value==old[key],(row['device'],key)"
    assert old.count(before)==1 and path.read_text()==old.replace(before,after,1)
    test = helpers/'test_small_sft_operator_shapes_costs.py'
    assert hashlib.sha256(test.read_bytes()).hexdigest()==pins[str(test)]
    xml = artifacts/'operator-shapes-costs-CPU-v1/pytest.xml'
    suites = list(ET.parse(xml).getroot().iter('testsuite'))
    assert sum(int(s.attrib['tests']) for s in suites)==4
    assert all(int(s.attrib.get(k,0))==0 for s in suites for k in ('failures','errors','skipped'))
    assert not (artifacts/'operator_shapes_costs_v1.json').exists()
    output.mkdir(parents=True,exist_ok=False)
    command = [str(root/'benchmarks/.venv/bin/python'),str(path),
        '--stats',str(artifacts/'operator-shapes-nsys-stats-v1'),
        '--summary',str(artifacts/'operator_shapes_nsys_summary_v1.json'),
        '--output',str(artifacts/'operator_shapes_costs_v1.json')]
    result = subprocess.run(command,capture_output=True,text=True,timeout=45,cwd=root,
        env=dict(os.environ,PYTHONPATH=str(helpers)+os.pathsep+str(root)))
    (output/'stdout').write_text(result.stdout)
    (output/'stderr').write_text(result.stderr)
    assert result.returncode==0,result.stdout[-2000:]+result.stderr[-2000:]
    (output/'result.json').write_text(json.dumps(dict(passed=True,command=command,
        reused_label_tests=4,reused_test_xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
        prior_source_archives=len(pins),scope='Only window tuple/list representation corrected; exact values, full original report replay and all semantic guards retained.'),indent=2)+'\n')
