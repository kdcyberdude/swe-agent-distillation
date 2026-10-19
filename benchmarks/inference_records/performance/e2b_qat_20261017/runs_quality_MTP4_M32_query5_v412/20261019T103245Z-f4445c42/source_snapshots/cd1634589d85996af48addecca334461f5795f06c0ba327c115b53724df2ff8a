"""Verify immutable native MTP inputs before entering the unchanged ADK runner."""
import argparse
import json
from pathlib import Path
import runpy
import sys

from inference_adk_qat_attention_probe import sha


def validate_inputs(spec, *, draft_tokens=2):
    if draft_tokens not in (2, 4):
        raise ValueError('The ADK launcher admits only two or four native MTP drafts')
    assistant = spec['assistant']
    if assistant['revision'] != '2d874ef7d29f9a30599a1e4b3c1cbc9595f005df' or len(assistant['files']) != 6:
        raise ValueError('Require the verified public BF16 Gemma4 E2B assistant')
    directory = Path(assistant['directory'])
    for row in assistant['files']:
        path = directory/row['name']
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Immutable MTP assistant changed')
    witness = Path(spec['mtp_committed_witness'])
    if sha(witness) != spec['mtp_committed_witness_sha256']:
        raise ValueError('Native committed-position witness changed')
    proof = json.loads(witness.read_text())
    if (not proof['committed_positions_qualified'] or len(proof['per_architecture']) != 2
            or not all(row['committed_positions_qualified']
                and (row.get('native_runtime') or {}).get('drafts') == draft_tokens
                for row in proof['per_architecture'])):
        raise ValueError('Both native MTP position witnesses must pass at the matching draft depth')
    flags = json.loads((Path(spec['prepared'])/'run-config.json').read_text())['vllm_extra_args']
    expected = dict(method='mtp', model='/assistant', num_speculative_tokens=draft_tokens,
        quantization=None, rejection_sample_method='standard')
    scheduler = 'MtpObservedScheduler' if draft_tokens == 2 else 'Mtp4ObservedScheduler'
    if (flags.count('--speculative-config') != 1
            or json.loads(flags[flags.index('--speculative-config')+1]) != expected
            or flags[flags.index('--scheduler-cls')+1] != 'inference_adk_qat_mtp_scheduler.'+scheduler
            or spec['step_observer_source'] != 'inference_adk_qat_mtp_scheduler.py'):
        raise ValueError(f'Require native MTP{draft_tokens}/standard verification and the qualified target-work ledger')


def main(*, draft_tokens=2):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    validate_inputs(json.loads(args.spec.read_text()), draft_tokens=draft_tokens)
    # Retain existing actor diagnostics without changing the shared retention
    # source or any live worker's imported files.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    runpy.run_module('inference_adk_qat_fork_run', run_name='__main__')


if __name__ == '__main__':
    main()
