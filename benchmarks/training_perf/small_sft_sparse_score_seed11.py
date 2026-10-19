"""Original matched seed11 initialization with the sparse score recipe."""
from pathlib import Path
from types import FunctionType

import small_sft_sparse_score_run as recipe
import small_sft_zero_reconstruction_seed11 as parent

rewrite = FunctionType(parent.rewrite.__code__, {**vars(parent), 'recipe': recipe})


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path), _seed11_native=parent.seed11))
