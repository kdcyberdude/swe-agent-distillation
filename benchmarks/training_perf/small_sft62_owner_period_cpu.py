"""One bounded collector rebuild/self-tests and observation/immutable-prefix proofs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    here = Path(__file__).parent
    command = [sys.executable,str(here/'small_sft62_owner_period_build.py'),'--output',str(a.output/'collector')]
    with (a.output/'build.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=100,check=True)
    command = ['/home/kd/.local/bin/uv','--cache-dir',str(a.output/'uv-cache'),'run',
        '--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',
        str(here/'test_small_sft62_owner_period.py'),str(here/'test_small_sft_counter_prefix.py'),
        '--junitxml',str(a.output/'pytest.xml'),'-o','cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=45,check=True)
    proof = json.loads((a.output/'collector/result.json').read_text())
    (a.output/'result.json').write_text(json.dumps(dict(passed=proof['passed'],device_collection_attempts=0,
        scope='Original24C++rejectioncases and fresh CPU ownership cadence/source/invalid-prefix proofs. Sampling10ms, decode100ms, ownership1Hz plus unchanged parent1Hz and setup/forcedStop checks, RSS100ms, alloriginalbyte/timestamp/cap checks retained; no device collection or arithmetic change.'),indent=2)+'\n')
