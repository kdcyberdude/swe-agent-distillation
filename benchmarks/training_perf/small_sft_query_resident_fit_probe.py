"""Retained natural32K bracket: one N16 query-resident primal, seven samples."""
import inspect

import small_sft_forward_resources_probe as parent


def rewrite(source):
    edits = [
        ('import small_sft_forward_resources as candidate','import small_sft_query_resident_fit as candidate'),
        ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",'native_cases = {}'),
        ('            samples = []\n            for _ in range(5):','            samples = []\n            walls = []\n            for _ in range(7):'),
        ('                begin.record()\n                result = fn()','                began = time.perf_counter()\n                begin.record()\n                result = fn()'),
        ('                samples.append(begin.elapsed_time(end) / 1000)','                walls.append(time.perf_counter()-began)\n                samples.append(begin.elapsed_time(end) / 1000)'),
        ('            row.update(seconds=samples, median_seconds=statistics.median(samples))','            row.update(seconds=samples,wall_seconds=walls,median_seconds=statistics.median(samples))'),
    ]
    for before,after in edits:
        if source.count(before) != 1:
            raise ValueError('Exact original full-length primal screen required')
        source = source.replace(before,after,1)
    return source


if __name__ == '__main__':
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()
