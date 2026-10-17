"""Preserve the queue-pinned plan spelling through the pipeline CLI.

Result artifacts live behind a repository symlink. Resolving the plan to its
disk target breaks the existing exact plan-path/source/lease checks. Normalize
only to an absolute path; retain the pinned spelling and all original gates.
"""
import inspect

try:
    from . import large_sft_token_pipeline_diagnostics as parent
except ImportError:
    import large_sft_token_pipeline_diagnostics as parent


def normalized_main(function,entry):
    original=inspect.getsource(function)
    source=parent.parent.layers.stage.fast.local.attention.replace(original,[
        ('controller(args.plan.resolve(),args.output)',
         'controller(args.plan.absolute(),args.output)',1),
    ])
    scope={**function.__globals__,'__file__':str(entry)}
    exec(compile(source,str(entry)+':keep_pinned_plan_path','exec'),scope)
    return scope['main']


main=normalized_main(parent.main,__file__)


if __name__=='__main__':main()
