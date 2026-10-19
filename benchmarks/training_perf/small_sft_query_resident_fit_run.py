"""Exclusive six-board lease and sequential original-shape primal screens."""
from pathlib import Path


if __name__ == '__main__':
    source = Path(__file__).with_name('small_sft_forward_pipeline_run.py').read_text()
    for before,after in [('small_sft_forward_pipeline_probe.py','small_sft_query_resident_fit_probe.py'),
                         ("'inner2'","'resident_query_fit'"),('len(row[\'seconds\'])==5',"len(row['seconds'])==7 and len(row['wall_seconds'])==7"),
                         ('native-before/candidate/native-after5samples','native-before/candidate/native-after7samples')]:
        if source.count(before) != 1:
            raise ValueError('Exact existing bounded forward controller required')
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':controller','exec'))
