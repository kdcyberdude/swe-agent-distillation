"""Compile the actual native CUTE copy partition without Torch or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepared = json.loads((args.sources/'result.json').read_text())
    assert prepared['passed']
    assert prepared['packages']['cutlass']['revision'] == 'da5e086dab31d63815acafdac9a9c5893b1c69e2'
    header = args.sources/'flash/csrc/flash_attn/src/kernel_traits.h'
    raw = header.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '880a6f432613dc01979a605d304da75985f9ed34ff66f1f4ded85fc90b7047ac'
    native = raw.decode().split('using GmemTiledCopydQaccumAtomicAdd =', 1)[1].split('));', 1)[0]
    assert all(value in native for value in ('AutoVectorizingCopyWithAssumedAlignment<128>',
        'Shape <_8, _32>', 'Stride<_32, _1>', 'Shape < _1, _1>'))
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).with_name('small_sft_flash_coloring_layout.cpp')
    executable = args.output/'copy-partition'
    command = ['/usr/bin/c++', '-std=c++17', '-O2', str(source), '-o', str(executable),
        '-I'+str(args.sources/'cutlass/include'), '-I/usr/local/cuda/include',
        '-I/usr/local/cuda/include/cccl']
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    (args.output/'compile.stdout').write_text(result.stdout)
    (args.output/'compile.stderr').write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=5)
    (args.output/'check.stdout').write_text(result.stdout)
    (args.output/'check.stderr').write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == dict(passed=True, threads=256, values_per_thread=64,
                         unique_coordinates_per_head=16384, unique_addresses_eight_heads=131072)
    report.update(command=command, executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        scope='Host compilation of the pinned native dQ copy partition proves one thread owns '
              'each accumulator address within a CTA. Combines with the separate 18-phase '
              'whole-query-tile disjointness proof. No Torch import, GPU allocation or CUDA '
              'execution; floating-point repeatability, accuracy and speed remain unproved.')
    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
