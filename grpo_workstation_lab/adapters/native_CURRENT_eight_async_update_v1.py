"""Explicit short candidate only; original whole long/default path before fast imports."""
import json
import sys
from types import FunctionType

import native_CURRENT_shared_MLP_stream_update_v1 as original


def selection(args):
    selected = original.selection(args)
    if selected['changed_runtime_enabled']:
        selected['effective_profile'] = 'controlled_CURRENT_shared_MLP_eight_streams_cudaMallocAsync'
    return selected


def run(args):
    selected = selection(args)
    if selected['changed_runtime_enabled'] and not args.execute and not args.preflight:
        return selected
    if not selected['changed_runtime_enabled']:
        return original.run(args)  # No eight/allocator import, flags or scope on the whole long fallback.
    if args.controlled_arm != 'candidate' or args.runtime_manifest is None:
        raise ValueError('One explicit candidate with its exact new ROOT manifest required')
    import native_CURRENT_eight_async_gate_v1 as gate
    gate.before_torch()
    manifest = json.loads(args.runtime_manifest.read_text())
    if manifest['id'] != gate.IDENT or manifest['controlled_arm'] != 'candidate':
        raise ValueError('Only the create-once eight/async CURRENT namespace admitted')
    gate.source_gate(manifest)
    import native_CURRENT_eight_async_runtime_v1 as runtime
    return runtime.run(args, selected)


main = FunctionType(original.main.__code__, {**vars(original), 'run': run, '__doc__': __doc__},
    original.main.__name__, original.main.__defaults__, original.main.__closure__)
main.__kwdefaults__ = original.main.__kwdefaults__


if __name__ == '__main__': main()
