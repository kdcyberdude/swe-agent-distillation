"""Reuse the original TRAIN route compiler for canonical task8 metadata.

Original collector, sampler, grader, limits and CURRENT joins are unchanged.
The caller still supplies actual source admission, leases and service owners.
"""
import hashlib
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-grpo-cycle-task8-'
ORIGINAL = HERE / 'grpo31_TRAIN7_routes_resume_20261008.py'
ORIGINAL_SHA = '495983830e9b4d4996866a5588bff8e6cfa368b8326bb8abea25829e0ab7b88e'
SELECTION = HERE / 'baseline32k-large-grpo-cycle-task8-selection-v3.json'


def _load():
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Unchanged original TRAIN metadata route compiler required')
    spec = importlib.util.spec_from_file_location('original_TRAIN7_routes', ORIGINAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_prior = _load()
SOURCES = _prior.SOURCES
NAMES = {name: PREFIX + name.split('_TRAIN_', 1)[1].replace('_resume_20261008.py', '-v1.py')
         for name in SOURCES}
ROUTES = dict(_prior.ROUTES)
for original, target in NAMES.items():
    ROUTES[original] = target
    ROUTES[original.removesuffix('.py')] = target.removesuffix('.py')
    ROUTES[SOURCES[original]] = hashlib.sha256((HERE / target).read_bytes()).hexdigest()
ROUTES.update({
    'grpo31-base-remaining-independent-TRAIN-K6-persistent-resume-20261008-prespec-v2.json': SELECTION.name,
    'c84b08fc05460ed3b91948b10ac6a883160551d104666e263b3bbdd76b838c49': hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
    'grpo31-base-remaining-independent-TRAIN-resume-20261008-source-packet-v2.json': PREFIX + 'source-packet-v1.json',
    'grpo31_base_epoch_remaining_binder_TRAIN_site_resume_20261008': PREFIX + 'site-v1',
    'grpo31-base-remaining-independent-TRAIN-epoch': PREFIX + 'epoch',
    'grpo31_TRAIN_rich3882_epoch': 'baseline32k_large_grpo_requests7505_epoch',
    'rich_3882': 'requests_7505',
    '(?:agent|verify)-\\d+-rich_3882\\Z': '(?:agent|verify)-\\d+-requests_7505\\Z',
    '_grpo31_TRAIN_rich3882_original_cleanup': '_baseline32k_large_grpo_requests7505_original_cleanup',
})
_namespace = dict(vars(_prior), HERE=HERE, SOURCES=SOURCES, NAMES=NAMES, ROUTES=ROUTES)
_function = _prior.routed_tree
if sum(type(x) is int and x == 7 for x in _function.__code__.co_consts) != 1:
    raise ValueError('One original canonical task number metadata seam')
_constants = tuple(8 if type(x) is int and x == 7 else x for x in _function.__code__.co_consts)
_code = _function.__code__.replace(co_consts=_constants)
if _code.replace(co_consts=_function.__code__.co_consts) != _function.__code__:
    raise ValueError('Original route compiler inverse differs')
routed_tree = FunctionType(_code, _namespace, _function.__name__, _function.__defaults__, _function.__closure__)
_namespace['routed_tree'] = routed_tree
bind = FunctionType(_prior.bind.__code__, _namespace, _prior.bind.__name__,
                    _prior.bind.__defaults__, _prior.bind.__closure__)


if __name__ == '__main__':
    print('{"default_off":true,"original_route_compiler_reused":true,"GPU_Docker_framework_calls":0}')
