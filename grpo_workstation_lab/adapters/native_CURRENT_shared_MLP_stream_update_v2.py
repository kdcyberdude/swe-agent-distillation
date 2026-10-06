"""Default-off candidate audit metadata hook; original V1 entry and core retained."""
from types import FunctionType

import native_CURRENT_shared_MLP_stream_update_v1 as original


def run(args):
    selected = original.selection(args)
    if (not selected['changed_runtime_enabled'] or args.controlled_arm != 'candidate'
            or not args.execute and not args.preflight):
        return original.run(args)
    if args.runtime_manifest is None:
        raise ValueError('Controlled CURRENT execution requires the exact ROOT runtime manifest')
    import native_CURRENT_candidate_audit_provenance_gate_v1 as shim
    return shim.run(args, selected)


main = FunctionType(original.main.__code__, {**vars(original), 'run': run},
    original.main.__name__, original.main.__defaults__, original.main.__closure__)
main.__kwdefaults__ = original.main.__kwdefaults__


if __name__ == '__main__': main()
