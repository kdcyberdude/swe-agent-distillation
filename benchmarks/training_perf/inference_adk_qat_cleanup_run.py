"""Run an explicitly pinned, bounded generated-artifact cleanup container."""
import argparse
import json
from pathlib import Path
import shutil
import signal
import subprocess


def run(spec, output):
    command = spec['command']
    name = spec['container']
    if command[:2] != ['docker', 'run'] or command[command.index('--name') + 1] != name:
        raise ValueError('Require the declared cleanup container')
    output.mkdir(parents=True, exist_ok=False)

    def stop(signum, frame):
        raise KeyboardInterrupt('Cleanup interrupted by the queue')

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (output / 'cleanup.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           timeout=1100, check=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
        signal.signal(signal.SIGTERM, previous)
        receipt = Path(spec['receipt'])
        if receipt.is_file():
            shutil.copyfile(receipt, output / 'receipt.json')
    if not json.loads((output / 'receipt.json').read_text()).get('completed'):
        raise ValueError('Cleanup did not complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.spec.read_text()), args.output)
