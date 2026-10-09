"""Prepare held CPU routes that retain every actual episode/chunk plan separately."""
import argparse
import json
from pathlib import Path

import grpo31_base_epoch_remaining_binder_TRAIN_prepare_resume_20261008 as helper
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_v2_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_v3_resume_20261008 as reader

HERE = helper.HERE


def values(proof):
    prefix = worker.names(0); witness = json.loads(Path(proof).read_text()); values = {}
    for mode in ('audit', 'chunk', 'join'):
        old = HERE / (prefix + '-readout-' + mode + '-preparation-v2.json')
        value = json.loads(old.read_text()); sources = dict(value['source_sha256'])
        for path in (Path(reader.__file__).resolve(), Path(__file__).resolve(), Path(proof).resolve(), Path(witness['proof_source']['path'])):
            sources[str(path)] = helper.sha(path)
        value.update(source_sha256=dict(sorted(sources.items())), reader=helper.link(reader.__file__), CPU_proof=helper.link(proof),
            held_predecessor=helper.link(old),
            exact_actual_route_contract='Audit unique per epoch; chunk unique per earned attempt/current-call start; join unique per earned attempt. Original admission/guards/math/resource caps preserved.',
            command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode, '--epoch', '0',
                '--plan', '{root_earned_exact_admitted_plan}', '--output', '{root_append_only_actual_output}'])
        values[mode] = value
    return values


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--seal-held', action='store_true'); parser.add_argument('--proof', type=Path); args = parser.parse_args()
    if not args.seal_held: print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0}'); return
    if args.proof is None or json.loads(args.proof.read_text())['status'] != 'PASS': raise ValueError('Completed exact earned-route source proof required')
    print(json.dumps({mode: helper.write(HERE / (worker.names(0) + '-readout-' + mode + '-preparation-v3.json'), value)
        for mode, value in values(args.proof).items()}, indent=2))


if __name__ == '__main__': main()
