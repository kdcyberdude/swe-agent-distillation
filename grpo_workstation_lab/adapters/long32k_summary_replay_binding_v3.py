"""Genuine episode3 actions; validate raw-to-acting-API source before replay."""
import argparse
import json
from pathlib import Path
import tempfile
from types import FunctionType, ModuleType

import long32k_summary_replay_binding_v1 as frozen
import long32k_summary_episode_entry_v3 as episode
import summary_fidelity_API_projection_v1 as projection

ROOT, LAB, require, sha = frozen.ROOT, frozen.LAB, frozen.require, frozen.sha
DIRECTORY = LAB / 'experiments/LONG32KSUMMARYEPISODE3'
RUN = DIRECTORY / 'base/attempt_02_seed_2026100302'
require(frozen.freeze.__code__.co_consts.count('LONG32KSUMMARYEPISODE1') == 1
    and frozen.freeze.__code__.co_consts.count(64) == 1, 'Frozen episode binding constants changed')
_freeze_code = frozen.freeze.__code__.replace(co_consts=tuple(
    'LONG32KSUMMARYEPISODE3' if value == 'LONG32KSUMMARYEPISODE1' else
    128 if value == 64 else value for value in frozen.freeze.__code__.co_consts))


def freeze(output):
    raw = json.loads((RUN / 'trajectory.json').read_text())
    visible, proof = projection.validate_projection_receipts(RUN, raw)
    completed = json.loads((DIRECTORY / 'result.json').read_text())
    require(completed['actual_compactions'] > 0
        and completed['raw_to_acting_API_projection_proof'] == proof
        and proof['complete_per_message_source_equality_verified'] is True
        and proof['first_two_projected_base_messages_verified'] is True
        and proof['raw_trajectory_preserved'] is True
        and proof['raw_message_count'] == proof['projected_message_count'] == len(raw['messages']),
        'Exact completed raw-to-acting-API source projection required')
    preparation = ModuleType('episode3_projected_source_preparation')
    preparation.__dict__.update(frozen.preparation.__dict__)

    def segments_from_capture(*args, **kwargs):
        require(kwargs['trajectory_messages'] == raw['messages'], 'Original raw trajectory changed')
        kwargs['trajectory_messages'] = visible
        return frozen.preparation.segments_from_capture(*args, **kwargs)

    preparation.segments_from_capture = segments_from_capture
    original = FunctionType(_freeze_code, {**frozen.__dict__, **globals(), 'preparation': preparation})
    with tempfile.TemporaryDirectory() as directory:
        value = original(Path(directory) / 'inherited_rejoin.json')
    value['raw_to_acting_API_projection_proof'] = proof
    value['source_coverage_scope'] = ('Every indexed acting-API source message is revalidated against the preserved '
        'raw trajectory by the same installed preparation helper; all original actor actions and densities unchanged.')
    sources = value['source_sha256']
    for relative, expected in projection.source_pins().items():
        require(relative not in sources or sources[relative] == expected, 'Projection source closure conflict')
        sources[relative] = expected
    for path in (RUN / projection.RECEIPTS, Path(frozen.__file__)):
        sources[str(path.relative_to(ROOT))] = sha(path)
    require(sources[str((RUN / 'trajectory.json').relative_to(ROOT))] == proof['raw_trajectory_file_sha256']
        and sources[str((RUN / projection.RECEIPTS).relative_to(ROOT))] == proof['projection_receipts_sha256'],
        'Original raw trajectory/projection receipt bytes changed')
    for relative, expected in sources.items(): require(sha(ROOT / relative) == expected, 'Evidence changed during freeze')
    with Path(output).open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    return value


validate = FunctionType(frozen.validate.__code__, {**frozen.__dict__, **globals(), 'freeze': freeze})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
