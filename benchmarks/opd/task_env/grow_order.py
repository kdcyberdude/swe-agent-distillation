"""Append newly validated tasks to the training order while training reads it (validate.py --after-batch).

v2/order.py orders every env-ok task (groups of 8 distinct repositories, difficulty ramp); its output goes to a
temporary file. Tasks of that ordering not yet in --out are appended to --out in that ordering's order, as whole
lines in one append (order/group numbers continue the file's), so earlier lines never change and a reader never
sees half a row. A task listed earlier whose status later turns not-ok stays listed; training drops it by its
status row. order.py's skipped list replaces --skipped atomically.

    python3 benchmarks/opd/task_env/grow_order.py
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, complete_lines  # noqa: E402

V2 = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2')


def task_id(row):
    return row.get('task_id') or row['instance_id']


def grow(out, ordered_rows):
    """Append the rows of `ordered_rows` whose task is not in `out` yet; returns how many were appended."""
    if out.exists() and out.stat().st_size and not out.read_bytes().endswith(b'\n'):
        raise SystemExit(f'{out} ends in a partial line; not appending')
    existing = [json.loads(line) for line in complete_lines(out) if line.strip()]
    known = {task_id(r) for r in existing}
    group = max((r.get('group', -1) for r in existing), default=-1) + 1
    new = [r for r in ordered_rows if task_id(r) not in known]
    lines = []
    for index, row in enumerate(new):
        row = dict(row, order=len(existing) + index, group=group + index // 8)
        lines.append(json.dumps(row) + '\n')
    if lines:
        descriptor = os.open(out, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
        try:
            data = ''.join(lines).encode()
            if os.write(descriptor, data) != len(data):
                raise OSError(f'short append to {out}')
        finally:
            os.close(descriptor)
    return len(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--order-script', type=Path, default=V2 / 'order.py')
    parser.add_argument('--out', type=Path, default=V2 / 'train_order.jsonl')
    parser.add_argument('--skipped', type=Path, default=V2 / 'skipped.jsonl')
    args = parser.parse_args()
    work = ENV / 'grow_order'
    work.mkdir(exist_ok=True)
    with (work / 'lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        full, skipped = work / 'ordered.jsonl', args.skipped.with_name(f'.{args.skipped.name}.{os.getpid()}.tmp')
        subprocess.run([sys.executable, '-I', str(args.order_script), '--out', str(full), '--skipped', str(skipped)],
                       check=True, capture_output=True, timeout=600)
        added = grow(args.out, [json.loads(line) for line in complete_lines(full) if line.strip()])
        os.replace(skipped, args.skipped)
        print(json.dumps(dict(appended=added, out=str(args.out))))


if __name__ == '__main__':
    main()
