"""Default-off prefix6 binding for the fresh seed5B CURRENT4/root-review3 route."""
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_prefix6_ready_resume_20261008 as prior

PRIOR_SHA = '07b71b0e971140f9ce62ac5099b13101ed4fed34ddc3ddc6831b9f43025e0cf4'
if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != PRIOR_SHA:
    raise ValueError('Frozen original full-six late-binding helper changed')


def main():
    routes = {'grpo31-base-epoch-group-seed5-resume-20261008-case-CURRENT-result-v3.json':
        'grpo31-base-epoch-group-seed5-resume-20261008-case-CURRENT-result-v4.json',
        'grpo31-base-epoch-group-seed5-resume-20261008-root-source-admission-v2.json':
        'grpo31-base-epoch-group-seed5-resume-20261008-root-source-admission-v3.json'}
    if len([value for value in prior.main.__code__.co_consts if isinstance(value, str) and value in routes]) != 2:
        raise ValueError('Exactly two prospective root-earned seed5B export routes')
    code = prior.main.__code__.replace(co_consts=tuple(routes.get(value, value) if isinstance(value, str) else value
        for value in prior.main.__code__.co_consts))
    namespace = {**prior.main.__globals__, '__file__': __file__}
    function = FunctionType(code, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
