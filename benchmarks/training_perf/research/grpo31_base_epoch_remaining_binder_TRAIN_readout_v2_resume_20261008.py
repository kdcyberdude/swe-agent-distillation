"""Exact clean held TRAIN metadata routes for original CPU audit/CURRENT reader."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_TRAIN_readout_resume_20261008 as prior
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_v2_resume_20261008 as supervisor

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != 'cb299da75cb4f4f80b2513310e6d5183011a477c58a8877eafe69c9774b80974':
    raise ValueError('Frozen original TRAIN CPU reader changed')
HERE = prior.HERE
ROOT = prior.ROOT
CHUNK_CALLS = prior.CHUNK_CALLS
FORBIDDEN = prior.FORBIDDEN
audit = prior.audit
export_chunk = prior.export_chunk
join_chunks = prior.join_chunks
numeric_gate = prior.numeric_gate
chunk_tree = prior.chunk_tree
bind_original_affinity = prior.bind_original_affinity


def prepared(epoch):
    namespace = prior.prepared(epoch); prefix = supervisor.names(epoch)
    namespace.update(__file__=str(Path(supervisor.__file__).resolve()),
        JOB=ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / ('grpo31_TRAIN_rich3882_epoch' + str(epoch) + '_resume_20261008_v2'),
        GPU_PLAN=HERE / (prefix + '-admitted-plan-v3.json'), GPU_PREP=HERE / (prefix + '-preparation-v2.json'),
        MANIFEST_PREP=HERE / (prefix + '-manifest-preparation-v2.json'))
    tree, _ = prior.original.prior.prior.archive_tree(5); seams = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py':
            node.value = Path(supervisor.__file__).name; seams += 1
    if seams != 1: raise ValueError('Exactly one clean actual TRAIN archive route')
    exec(compile(tree, __file__ + ':archive', 'exec'), namespace)
    return namespace


_globals = dict(prior.admission.__globals__, supervisor=supervisor)
_code = prior.admission.__code__.replace(co_consts=tuple('-preparation-v2.json' if item == '-preparation-v1.json'
    else '-admitted-plan-v3.json' if item == '-admitted-plan-v2.json' else item for item in prior.admission.__code__.co_consts))
admission = FunctionType(_code, _globals, prior.admission.__name__, prior.admission.__defaults__, prior.admission.__closure__)
admission.__kwdefaults__ = prior.admission.__kwdefaults__


def main():
    namespace = dict(prior.main.__globals__, prepared=prepared, admission=admission)
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
