"""Same V1 math/load; switch installed norm phase without FSDP state hooks."""
from types import FunctionType,SimpleNamespace

import matched_cast_norm_two_case_world3_v1 as frozen

for name,value in frozen.__dict__.items():
    if not name.startswith('__'):globals()[name]=value

IDENT='MATCHEDCASTNORMTWOCASEWORLD3V2'
UNIT='grpo-lab-matchedcastnormtwocaseworld3v2.service'


def phase_switch(policy,preweight_bf16=True):
    if type(preweight_bf16) is not bool:raise ValueError('Exact phase boolean required')
    before={name:id(value) for name,value in policy.named_parameters()}
    modules=[module for module in policy.text_model.modules() if getattr(module,'with_scale',False)]
    if len(modules)!=361 or any(module.forward.__func__ is not frozen.norm.chunked_forward for module in modules):
        raise ValueError('Exact361 already-installed weighted RMS bindings required')
    for module in modules:module._grpo_actor_preweight_bf16=preweight_bf16
    if before!={name:id(value) for name,value in policy.named_parameters()}:
        raise ValueError('Boolean phase switch changed parameter identities')
    return policy


# Actual norm hooks are installed once on meta by frozen.make_policy, before FSDP.
make_policy=frozen.make_policy
norm=SimpleNamespace(__file__=frozen.norm.__file__,select_actor_matched_cast_rmsnorm=phase_switch)
_base_preflight=FunctionType(frozen.prior.preflight.__code__,
    {**frozen.prior.__dict__,'IDENT':IDENT,'UNIT':UNIT,'__file__':__file__})
preflight=FunctionType(frozen.preflight.__code__,globals())
run=FunctionType(frozen.run.__code__,globals())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
