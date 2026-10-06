"""Default-off startup successor; entire original long path before fast imports."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType
import native_CURRENT_shared_MLP_stream_update_v1 as original

IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'


def selection(args):
    selected = original.selection(args)
    if selected['changed_runtime_enabled']:
        selected['effective_profile'] = 'controlled_CURRENT_all32_mixed_outer_MLP_assigned_six_preparation'
    return selected


def run(args):
    selected = selection(args)
    if not selected['changed_runtime_enabled']: return original.run(args)
    if not args.execute and not args.preflight:
        return {**selected, 'status': 'CPU_dispatch_only', 'GPU_actions': 0, 'qualification_claimed': False}
    if args.controlled_arm != 'candidate' or args.runtime_manifest is None:
        raise ValueError('One explicit assigned preparation candidate manifest required')
    manifest = json.loads(args.runtime_manifest.read_text())
    if manifest['id'] != IDENT: raise ValueError('Exact new create-once assigned preparation ID required')
    import native_CURRENT_assigned_six_preparation_runtime_v1 as runtime
    runtime.gate.before_torch()
    runtime.assigned_source_gate(manifest)
    if args.execute: runtime.configure_worker(args.runtime_manifest)
    return runtime.run(args, selected)


_main = FunctionType(original.main.__code__, {**vars(original), 'run': run, '__doc__': __doc__},
    original.main.__name__, original.main.__defaults__, original.main.__closure__)
_main.__kwdefaults__ = original.main.__kwdefaults__


def main(argv=None):
    words = sys.argv[1:] if argv is None else list(argv)
    if '--assigned-writer' not in words: return _main(argv)
    parser = argparse.ArgumentParser(description='Exact owned assigned preparation child; default no execution')
    parser.add_argument('--assigned-writer', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--rank', type=int, choices=range(6), required=True)
    args = parser.parse_args(words)
    if not args.execute:
        return {'status': 'CPU_dry_assigned_writer', 'GPU_actions': 0, 'Torch_imported': 'torch' in sys.modules}
    import native_CURRENT_assigned_six_preparation_runtime_v1 as runtime
    return runtime.run_assigned_writer(args.manifest.resolve(), args.rank)


if __name__ == '__main__': main()
