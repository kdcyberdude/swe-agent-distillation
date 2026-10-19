"""One complete model memory/gradient smoke; all original quotas retained."""
import small_sft_late_roots_probe as parent


source = parent.source
edits = [
    ('small_sft_late_roots_run.py', 'small_sft_projection_cache_run.py'),
    ("        allocator = read(folder/f'rank{rank}.allocator.json')['stats']",
     "        projections = mlp['projection_cache']\n"
     "        assert projections['restored'] and projections['bytes'] == 0\n"
     "        assert projections['selected_modules'] == 100 and projections['saved'] == projections['reused'] == 200\n"
     "        assert projections['backwards'] == projections['expected_backwards'] and 0 < projections['backwards'] <= 200\n"
     "        ledger = read(args.control.parent/'projection_cache_plan_v2.json')['rows'][rank]\n"
     "        assert projections['peak_bytes'] == projections['planned_peak_bytes'] == ledger['total_retained_bytes']\n"
     "        allocator = read(folder/f'rank{rank}.allocator.json')['stats']"),
    ('sparse_roots=roots,', 'sparse_roots=roots, projections=projections,'),
]
for before, after in edits:
    assert source.count(before) == 1, before
    source = source.replace(before, after, 1)
exec(compile(source, __file__+':projection-probe', 'exec'), globals())
