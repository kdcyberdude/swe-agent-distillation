"""Same FP32 arithmetic; admission protects the already earned actual capture link."""
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_fp32 as prior

PREP = prior.HERE / 'e2b-attention-bmm-alignment-resume-20261008-fp32-preparation-v2.json'


def plan_contract(prep, plan):
    prior.original.require(plan.get('capture_audit') == prep['capture_audit'], 'Earned actual capture link is protected')
    prior.original.plan_contract({key: value for key, value in prep.items() if key != 'capture_audit'}, plan)


def run(plan, output):
    def cases(binding):
        rows = prior.original.capture_cases(binding)
        return [row for name in prior.NAMES for row in rows if row['name'] == name]

    namespace = {**vars(prior.original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'NAMES': prior.NAMES, 'POLICY': prior.POLICY, 'capture_cases': cases,
                 'plan_contract': plan_contract, 'guard_owned_modules': prior.guard_owned_modules,
                 'f32_mm': prior.f32_mm}
    exec(compile(prior.source(), __file__ + ':same-arithmetic-earned-input-admission', 'exec'), namespace)
    return namespace['run'](plan, output)


if __name__ == '__main__':
    parser = prior.original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        prior.original.require(args.plan and args.output, 'Exact root plan and fresh output required')
        run(args.plan, args.output)
