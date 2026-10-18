"""Bounded all-six process-tree timeline of the measured stream regression."""
import argparse
import json
from pathlib import Path
import subprocess


def command(root, extension, output):
    return [
        '/usr/local/cuda-13/bin/nsys', 'profile', '--trace=cuda,nvtx',
        '--sample=none', '--cpuctxsw=none', '--cuda-event-trace=false',
        '--cuda-memory-usage=false', '--cuda-flush-interval=0', '--nccl-trace=none',
        '--capture-range=none', '--kill=none', '--wait=all', '--export=sqlite',
        '--output='+str(output/'trace'),
        str(root/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(root/'benchmarks/training_perf/small_sft_async_peer_forward_profile.py'),
        '--output', str(output), '--candidate', 'optimized', '--attention-cache',
        '--repeats', '1', '--resident-cache', '--compressible-extension', str(extension),
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compressible-extension', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    invocation = command(root, args.compressible_extension, args.output)
    (args.output/'nsys_invocation.json').write_text(json.dumps(invocation, indent=2)+'\n')
    result = subprocess.run(invocation, timeout=210, check=False)
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    (args.output/'nsys_result.json').write_text(json.dumps(dict(
        exit_code=result.returncode, output_bytes=size, diagnostic=True), indent=2)+'\n')
    assert size <= 2**30
    if result.returncode:
        raise SystemExit(result.returncode)
    assert (args.output/'trace.nsys-rep').is_file() and (args.output/'trace.sqlite').is_file()
