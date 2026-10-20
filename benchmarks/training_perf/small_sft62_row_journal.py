"""Persist every native step once; retain the exact final rank JSON bytes."""
import inspect
import json
import linecache

from small_sft62_sustained_worker import replace_exact

WRITE = '        (args.output / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "rows": rows}, indent=2) + "\\n")\n'
FINISH = '    if quality_fixture:\n        evaluate_quality(f"update{args.repeats}", optimizer)\n'
EDITS = [
    (WRITE, '        _row_journal.append(args.output, rank, row, rows)\n'),
    (FINISH, '    _row_journal.finish(args.output, rank, rows)\n' + FINISH),
]


class Journal:
    def __init__(self):
        self.records = 0
        self.full_writes = 0

    def full(self, output, rank, rows):
        (output / f'rank{rank}.json').write_text(json.dumps({'rank': rank, 'rows': rows}, indent=2) + '\n')
        self.full_writes += 1

    def append(self, output, rank, row, rows):
        with (output / f'rank{rank}.rows.jsonl').open('x' if self.records == 0 else 'a') as stream:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
        self.records += 1
        if self.records <= 2:
            self.full(output, rank, rows)

    def finish(self, output, rank, rows):
        if self.records != len(rows):
            raise ValueError('Every native row must be persisted before finalization')
        self.full(output, rank, rows)
        (output / f'rank{rank}.row-journal.json').write_text(json.dumps(dict(
            records=self.records, full_array_writes=self.full_writes,
            synchronous_per_step_journal=True, original_final_array_format=True,
            scope='Every original row synchronously appended and closed at the original write site. Warmup/first-update rank JSON retained; exact final full-array JSON written after the loop, including early continuous600 termination. All math, hashes, checks, energy queries, counters and GPU fences unchanged.'), indent=2) + '\n')


def transform(source):
    return replace_exact(source, EDITS)


def runner_source(source):
    return replace_exact(source, [('    runner.load = selected\n',
        '    runner.load = selected\n    _configure_row_journal(runner)\n')])


def install_runner(runner):
    original_load = runner.load
    def load(path, name):
        module = original_load(path, name)
        if path.name in ('sft.py', 'baseline32k-native-sft-loop-v1.py'):
            source = transform(inspect.getsource(module.main))
            filename = str(path) + ':row-journal'
            linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
            scope = {**module.main.__globals__, '_row_journal': Journal()}
            exec(compile(source, filename, 'exec'), scope)
            module.main = scope['main']
        return module
    runner.load = load


def inspect_journal(folder, updates):
    proofs = []
    for rank in range(6):
        proof = json.loads((folder / f'rank{rank}.row-journal.json').read_text())
        raw = (folder / f'rank{rank}.json').read_text()
        rows = json.loads(raw)['rows']
        journal = [json.loads(line) for line in (folder / f'rank{rank}.rows.jsonl').read_text().splitlines()]
        if (proof['records'] != updates + 1 or proof['full_array_writes'] != 3
                or not proof['synchronous_per_step_journal'] or not proof['original_final_array_format']
                or len(rows) != updates + 1 or journal != rows
                or [row['repetition'] for row in rows] != list(range(updates + 1))
                or raw != json.dumps({'rank': rank, 'rows': rows}, indent=2) + '\n'):
            raise ValueError('Complete journal and byte-exact original final array required')
        if any(not isinstance(row['gradient_sha256'], str) or len(row['gradient_sha256']) != 64 for row in rows):
            raise ValueError('Every original native gradient hash must be retained')
        proofs.append(proof)
    return proofs
