"""CPU flag classification and progress proof for omitting zero-tile ordering."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess

import small_sft_flash_ticket_cpu as original


def simulator(mask):
    source = inspect.getsource(original.simulate)
    edits = [
        ('if tickets[head][query] == block:', 'if not _mask(head, query) or tickets[head][query] == block:'),
        ('        assert tickets[head][query] == block',
         '        assert not _mask(head, query) or tickets[head][query] == block'),
        ('        tickets[head][query] += 1',
         '        if _mask(head, query):\n            tickets[head][query] += 1'),
        ("assert all(ticket == writers[-1]+1 for row in tickets for ticket, writers in zip(row, groups))",
         "assert all(ticket == (writers[-1]+1 if _mask(head, query) else writers[0]) for head, row in enumerate(tickets) for query, (ticket, writers) in enumerate(zip(row, groups)))"),
        ('all_query_tile_key_orders_exact=True', 'all_active_query_tile_key_orders_exact=True'),
    ]
    changed = source
    for before, after in edits:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before)
    assert inverse == source
    scope = {**vars(original), '_mask':mask}
    exec(compile(changed, __file__+':same-native-work-removed-zero-dependencies', 'exec'), scope)
    return scope['simulate']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).with_suffix('.cpp')
    executable = args.output/'flags-cpu'
    with (args.output/'compile.log').open('x') as log:
        subprocess.run(['g++', '-O2', '-std=c++17', str(source), '-o', str(executable)],
                       stdout=log, stderr=log, check=True, timeout=20)
    run = subprocess.run([str(executable)], text=True, capture_output=True, timeout=45, check=True)
    flags = json.loads(run.stdout)
    assert flags['passed'] and flags['cases'] == 24 and flags['signed_zero_addition_cases'] == 256
    rows = []
    for length in (65, 513, 1025, *original.geometry.TOKENS):
        queries = (length+63)//64
        masks = dict(none=lambda h,m:False, last=lambda h,m:m == queries-1,
            tail=lambda h,m:m >= max(0, (length-min(length, (436,1396,47,44,40,64)[h%6]))//64),
            alternating=lambda h,m:(h+m)%2 == 0,
            per_head=lambda h,m:bool(h%2) or m%7 == 0)
        for name, mask in masks.items():
            run_model = simulator(mask)
            for residents in ((2, 16) if length <= 1025 else (128, 170)):
                for policy in ('newest', 'random'):
                    row = run_model(length, residents, policy, 'key_major')
                    groups = original.geometry.writers(length)
                    active = sum(len(writers) for h in range(8) for m, writers in enumerate(groups) if mask(h,m))
                    row.update(mask=name, active_commits=active,
                        native_query_tile_work_unchanged=True, zero_tiles_not_ordered=True)
                    rows.append(row)
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, flags=flags, rows=rows,
        exact_native_work_simulator_inverse=True,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='CPU bit-scan coordinate/classification, signed-zero addition and finite scheduling proof only. '
              'All native query-tile work retained; only inactive dependency edges removed. '
              'The proposed CUDA flag must be immutable and derived from actual represented incoming dO. '
              'No CUDA implementation, finite-input attention algebra, GPU repeatability, cost or MFU proof. '
              'Nonfinite incoming values classify active. Actual padded rows are not read.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
