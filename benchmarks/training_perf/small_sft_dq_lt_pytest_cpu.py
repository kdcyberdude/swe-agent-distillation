"""Use the established isolated pytest runner for the dQ-only factory proof."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    command = ['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,
        '--with','pytest','python','-m','pytest','-q','-p','no:cacheprovider',
        str(Path(__file__).with_name('test_small_sft_dq_lt.py')),
        '--junitxml='+str(args.output/'pytest.xml')]
    result = subprocess.run(command,capture_output=True,text=True,timeout=70)
    (args.output/'pytest.stdout').write_text(result.stdout)
    (args.output/'pytest.stderr').write_text(result.stderr)
    assert result.returncode==0,result.stdout[-4000:]+result.stderr[-4000:]
    suite = ET.parse(args.output/'pytest.xml').getroot().find('testsuite')
    assert int(suite.attrib['tests'])==7
    assert all(int(suite.attrib[k])==0 for k in ('failures','errors','skipped'))
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,command=command,tests=7,
        scope='Original seven dQ-only factory/ownership/native-compressed/head4-head1 and backend-restoration checks using the repository uv-plus-pytest subprocess. CUDA unavailable and factory tests assert uninitialized CUDA. No numerical, CUDA/kernel, model/performance/quality/MFU qualification.'),indent=2)+'\n')
