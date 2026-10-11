"""Append-only source closure for the unchanged full-row learner12 diagnostic."""
import argparse
import os
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-root-v12')
worker, HERE = prior.worker, prior.HERE
EXTRA = {
    HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v5.py':
        '7fd720a868cf0eaf60bffc5e4ab3e213206c0c7ca16687d90e98d83b1e7ce996',
    HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v6.py':
        'b2dc90be4adaa872f1e3738c29a1c8a711453403042de5506a4bb16916bb62d9',
    worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/utils/generic.py':
        'b60d9ecbbaeadb084134dda4a9b92419d35d22af6bc882e062fd530f4e47a4e1',
}


def read(path):
    value = prior.read(path)
    if Path(path) == HERE/'baseline32k-large-grpo-capacity-review-v2.json':
        for source, digest in EXTRA.items():
            worker.require(worker.sha(source) == digest, 'Exact reviewed API/import source')
            value['additional_source_sha256'][str(source)] = digest
        value['additional_source_sha256'][str(Path(__file__).resolve())] = worker.sha(__file__)
    return value


before = prior.original_admit.__code__
changes = {'root-review-v12.json': 'root-review-v13.json', 'manifest-v12.json': 'manifest-v13.json'}
worker.require(all(before.co_consts.count(name) == 1 for name in changes), 'Two output names only')
code = before.replace(co_consts=tuple(changes.get(v, v) if isinstance(v, str) else v for v in before.co_consts))
namespace = dict(prior.original_admit.__globals__, read=read)
original_admit = FunctionType(code, namespace, 'original_admit', prior.original_admit.__defaults__)


def admit():
    worker.require(not worker.AP.exists(), 'No previous learner12 admission or dispatch')
    prior.calibrated_native()
    return original_admit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root CPU46 only')
        print(prior.namespace['json'].dumps(admit()))
    else:
        print('{"default_off":true,"GPU_framework_calls":0,"authority_calls":0}')
