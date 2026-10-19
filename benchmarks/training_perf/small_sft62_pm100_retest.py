"""Reuse successful unchanged C++ build; rerun corrected Python audit regression."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import small_sft62_pm100_build as build

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    proof = json.loads((a.build/'result.json').read_text())
    binary = a.build/'small_sft50_pm_collector'
    source = Path(__file__).parent/'research/small_sft50_pm_collector.cpp'
    if (not proof['passed'] or proof['sampling_period_ns'] != 100000000
            or hashlib.sha256(binary.read_bytes()).hexdigest() != proof['binary_sha256']
            or (a.build/'collector.cpp').read_text() != build.rewrite(source.read_text())):
        raise ValueError('Actual successful unchanged100ms C++ build/self-tests required')
    (a.output/'collector').symlink_to(a.build.resolve(strict=True),target_is_directory=True)
    here = Path(__file__).parent
    command = ['/home/kd/.local/bin/uv','--cache-dir',str(a.output/'uv-cache'),'run',
        '--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',
        str(here/'test_small_sft62_pm100.py'),str(here/'test_small_sft_counter_prefix.py'),
        '--junitxml',str(a.output/'pytest.xml'),'-o','cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=45,check=True)
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,device_collection_attempts=0,
        reused_successful_CPP_build=str(a.build),repeated_CPP_checks=False,
        scope='Original24C++rejections reused with exact generated-source andbinaryhash checks. Corrected Python closure audit, all100ms prefix/byte/cadence/ownPID-refresh and foreign-owner regressions rerun. No collector/controller/model code changed; no GPU calls.'),indent=2)+'\n')
