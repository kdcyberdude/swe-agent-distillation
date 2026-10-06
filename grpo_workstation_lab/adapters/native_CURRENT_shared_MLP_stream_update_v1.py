"""Default-off real V6 entry; long groups never import the changed runtime."""
import argparse
import json
import os
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]


def selection(args):
    records = json.loads(args.rollouts.read_text())
    lengths = [len(segment['input_ids']) for row in records for segment in row['segments']]
    if not lengths or max(lengths) > 32768:
        raise ValueError('Every complete original segment must fit32768 combined tokens')
    enabled = args.controlled_arm is not None and max(lengths) <= 8767
    return {'maximum_full_segment_tokens': max(lengths), 'changed_runtime_enabled': enabled,
        'effective_profile': 'controlled_CURRENT_shared_MLP_four_streams' if enabled else 'original_V6_factory25',
        'whole_original_fallback': not enabled}


def run(args):
    selected = selection(args)  # Before fast imports, flags, provider or manifest construction.
    if not args.execute and not args.preflight:
        return {**selected, 'status': 'CPU_dispatch_only', 'GPU_actions': 0, 'qualification_claimed': False}
    if not selected['changed_runtime_enabled']:
        require_original_flags()
        import resum_grpo_training_native_value_v6 as original
        argv = [str(original.__file__)]
        for name in ('base', 'rollouts', 'provenance', 'output', 'native_current_values', 'resume',
                'resume_compatibility', 'policy_version', 'next_policy_version', 'base_sha256',
                'policy_factory', 'learning_rate', 'maximum_segment_tokens'):
            value = getattr(args, name)
            if value is not None: argv.extend(['--' + name.replace('_', '-'), str(value)])
        for name in ('preflight', 'backward_only'):
            if getattr(args, name): argv.append('--' + name.replace('_', '-'))
        previous = sys.argv
        try:
            sys.argv = argv
            return original.main()  # Complete original CLI validation/configuration/update flow.
        finally:
            sys.argv = previous
    if args.runtime_manifest is None:
        raise ValueError('Controlled CURRENT execution requires the exact ROOT runtime manifest')
    import native_CURRENT_shared_MLP_stream_runtime_v1 as runtime
    return runtime.run(args, selected)


def require_original_flags():
    torch = sys.modules.get('torch')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') is not None or (torch is not None
            and (torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled())):
        raise ValueError('Whole original fallback requires its unchanged original flag mode')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=LAB.parent / 'models/gemma-4-31b-it-qat-w4a16-ct')
    for name in ('rollouts', 'provenance', 'output', 'native-current-values'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--resume-compatibility', type=Path)
    for name in ('policy-version', 'next-policy-version', 'base-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--policy-factory', choices=('qat_bf16_recomputed_policy_v25',), default='qat_bf16_recomputed_policy_v25')
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--maximum-segment-tokens', type=int, choices=(32768,), default=32768)
    parser.add_argument('--backward-only', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--controlled-arm', choices=('baseline', 'candidate'))
    parser.add_argument('--runtime-manifest', type=Path)
    args = parser.parse_args(argv)
    result = run(args)
    if result is not None: print(json.dumps(result, sort_keys=True))
    return result


if __name__ == '__main__': main()
