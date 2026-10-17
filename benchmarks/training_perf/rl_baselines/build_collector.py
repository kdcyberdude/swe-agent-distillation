"""CPU-only copy/build of the retained collector with its discarded-guard fix."""
import json
from pathlib import Path
import subprocess

from common import sha, write

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'research/baseline32k-pm20-collector-v1.cpp'
BASE_BUILD = HERE.parent / 'research/baseline32k-pm20-collector-v1-build'
BUILD = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v2')


def build():
    BUILD.mkdir(exist_ok=False)
    source = SOURCE.read_text()
    before = source.index('auto verify_mapping =')
    after = source.index('// No Decode', before)
    scope = source[before:after]
    old = 'for (size_t index = 0; index < cursor; ++index)'
    assert scope.count(old) == 1
    scope = scope.replace(old, 'for (size_t index = 1; index < cursor; ++index)')
    scope = scope.replace('<< cursor << ",\\\"all_bit_exact\\\":true}',
                          '<< cursor - 1 << ",\\\"discarded_guard_excluded\\\":true,\\\"all_bit_exact\\\":true}')
    generated = BUILD / 'collector.cpp'
    generated.write_text(source[:before] + scope + source[after:])
    command = json.loads((BASE_BUILD / 'build-command.json').read_text())['command']
    binary = BUILD / 'collector'
    command = [str(generated) if x == str(SOURCE) else str(binary)
               if x == str(BASE_BUILD / 'baseline32k-pm20-collector-v1') else x for x in command]
    for name in ('libcupti.so.13', 'libnvperf_host.so'):
        (BUILD / name).symlink_to((BASE_BUILD / name).resolve())
    subprocess.run(command, check=True)
    result = subprocess.run([str(binary), '--self-test'], capture_output=True, text=True, check=True)
    write(BUILD / 'build.json', dict(source=str(SOURCE), source_sha256=sha(SOURCE),
        generated_source_sha256=sha(generated), binary_sha256=sha(binary), command=command,
        self_test_stdout=result.stdout, self_test_stderr=result.stderr, GPU_calls=0,
        change='Only timestamp stability checks exclude already discarded sample0. '
               'All accepted intervals remain strict; metrics, image integrity, overflow, owners and leases unchanged.',
        observed_cause='All six failed captures had stored_timestamp_start_ns=0 for discarded sample0; '
                       'SDK converted its zero start to the current time during requery.'))
    print(BUILD)


if __name__ == '__main__':
    build()
