"""Queue-bound Nsight capture; raw report and SQLite retained under output."""
import argparse
import json
from pathlib import Path
import subprocess


def command(root, capture, extension, output):
    return [
        '/usr/local/cuda-13/bin/nsys', 'profile', '--trace=cuda,nvtx',
        '--sample=none', '--cpuctxsw=none', '--cuda-event-trace=false',
        '--cuda-memory-usage=false', '--cuda-flush-interval=0',
        '--nccl-trace=none', '--capture-range=nvtx',
        '--nvtx-capture=head_pair.measurements', '--capture-range-end=stop',
        '--kill=none', '--wait=all', '--export=sqlite',
        '--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0',
        '--output='+str(output/'trace'),
        str(root/'benchmarks/.venv/bin/torchrun'), '--standalone',
        '--nproc-per-node=6', '--',
        str(root/'benchmarks/training_perf/small_sft_head_pair_nsys_probe.py'),
        '--capture', str(capture), '--extension', str(extension),
        '--output', str(output),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'extension', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=False)
    invocation = command(root, args.capture, args.extension, args.output)
    (args.output/'nsys_invocation.json').write_text(json.dumps(invocation, indent=2)+'\n')
    result = subprocess.run(invocation, timeout=210, check=False)
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    (args.output/'nsys_result.json').write_text(json.dumps(dict(
        exit_code=result.returncode, output_bytes=size,
        scope='Diagnostic CUDA/NVTX trace. No throughput or MFU promotion.'), indent=2)+'\n')
    assert size <= 2**30
    if result.returncode:
        raise SystemExit(result.returncode)
    assert (args.output/'trace.nsys-rep').is_file() and (args.output/'trace.sqlite').is_file()


if __name__ == '__main__':
    main()
