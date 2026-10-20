"""Check requested and native logged graph sizes without claiming replay counts."""
import ast
import json
import re


def audit(expected, flags, command, native_text):
    sizes = expected['cudagraph_capture_sizes']
    assert sizes == sorted(set(sizes)) and all(type(n) is int and n > 0 for n in sizes)
    assert max(sizes) == expected['max_cudagraph_capture_size']
    for args in (flags, command):
        assert args.count('--compilation-config') == 1
        assert json.loads(args[args.index('--compilation-config') + 1]) == expected
    matches = re.findall(r'[\"\']?cudagraph_capture_sizes[\"\']?\s*[:=]\s*(\[[^\]]*\])', native_text)
    actual = [ast.literal_eval(value) for value in matches]
    assert actual and all(value == sizes for value in actual)
    return dict(requested=expected, native_capture_sizes=sizes, matching_headers=len(actual),
        scope='Requested CLI and native logged sizes only. Native descriptor rounding can add '
            'shapes; these headers do not prove per-call graph selection or replay counts.')
