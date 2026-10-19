"""Original bounded600/screen controller with the native-query worker selected."""
import inspect
from pathlib import Path
import sys

import small_sft62_sustained as parent
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    i = sys.argv.index('--completion-extension')
    extension = Path(sys.argv[i+1])
    del sys.argv[i:i+2]
    source = replace_exact(inspect.getsource(parent.main), [
        ("str(HERE/'small_sft62_sustained_worker.py')", "str(HERE/'small_sft62_native_observed_worker.py')"),
        ("        '--compressible-extension', str(a.compressible_extension)]",
         "        '--compressible-extension', str(a.compressible_extension), '--completion-extension', str(_completion_extension)]"),
    ])
    scope = dict(parent.main.__globals__, _completion_extension=extension)
    exec(compile(source, __file__+':controller', 'exec'), scope)
    scope['main']()
