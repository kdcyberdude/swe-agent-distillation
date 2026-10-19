"""Original matched seed11 with the qualified selective receiver schedule."""
import json
import os
from pathlib import Path
import sys
from types import FunctionType

import small_sft_selective_schedule_run as recipe
import small_sft_zero_reconstruction_seed11 as parent

rewrite = FunctionType(parent.rewrite.__code__, {**vars(parent), 'recipe': recipe})


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _seed11_native=parent.seed11)
    try:
        exec(compile(rewrite(path.read_text()), __file__+':recipe', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
