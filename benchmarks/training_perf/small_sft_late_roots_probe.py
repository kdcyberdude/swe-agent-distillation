"""One combined output/root storage screen with the original native control."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_probe.py')
source = path.read_text()
edits = [
    ('small_sft_late_outputs_run.py', 'small_sft_late_roots_run.py'),
    ("        allocator = read(folder/f'rank{rank}.allocator.json')['stats']",
     "        roots = mlp['late_sparse_roots']\n"
     "        assert roots['restored'] and roots['bytes'] == 0 and roots['saved'] == roots['reused'] == 40\n"
     "        assert roots['layers'] == list(range(15, 35)) and roots['peak_bytes'] == sparse['peak_bytes']\n"
     "        allocator = read(folder/f'rank{rank}.allocator.json')['stats']"),
    ('reports.append(dict(rank=rank, exact_state_tensors=exact, sparse=sparse,',
     'reports.append(dict(rank=rank, exact_state_tensors=exact, sparse=sparse, sparse_roots=roots,'),
]
for before, after in edits:
    assert source.count(before) == 1, before
    source = source.replace(before, after, 1)
exec(compile(source, __file__+':roots-probe', 'exec'), globals())
