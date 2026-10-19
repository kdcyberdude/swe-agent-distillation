"""Same three common weights, with original native local backward controls."""
from pathlib import Path
import sys

import small_sft_flash_ticket_native_common_point_binding as configured


def source():
    path = Path(__file__).with_name('small_sft_host_cache_common_point_run.py')
    original = path.read_text()
    before = 'small_sft_host_cache_common_point_binding'
    after = 'small_sft_flash_ticket_native_common_point_binding'
    assert original.count(before) == 2
    changed = original.replace(before, after)
    assert changed.replace(after, before) == original
    compile(changed, __file__+':original-native-control', 'exec')
    return changed


if __name__ == '__main__':
    option = sys.argv.index('--ticket-build')
    configured.configure(Path(sys.argv[option+1]))
    del sys.argv[option:option+2]
    exec(compile(source(), __file__+':original-native-control', 'exec'), globals())
