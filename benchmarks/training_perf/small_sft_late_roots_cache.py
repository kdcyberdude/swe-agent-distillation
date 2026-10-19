"""Install root packing after the current attention/MLP checkpoint contexts."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import small_sft_late_outputs_cache as current
import small_sft_late_roots as roots


@contextmanager
def binding(torch, gemma, **kwargs):
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    fixture = Path(__file__).parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    example = json.loads(fixture.read_text())['examples'][rank]
    with current.binding(torch, gemma, **kwargs) as state:
        with roots.binding(torch, gemma, example=example) as stats:
            state['late_sparse_roots'] = stats
            yield state
