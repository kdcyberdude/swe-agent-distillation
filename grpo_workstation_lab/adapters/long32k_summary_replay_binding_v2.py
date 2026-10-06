"""Episode128 binding; identical raw/native/context checks, validation only."""
import argparse
from pathlib import Path
from types import FunctionType, ModuleType

import long32k_summary_replay_binding_v1 as frozen
import long32k_summary_episode_entry_v2 as episode_source

episode = ModuleType('long32k_summary_episode2_binding_controls')
episode.__dict__.update(episode_source.previous.__dict__)
episode.__dict__.update(episode_source.__dict__)
ROOT, LAB, require, sha = frozen.ROOT, frozen.LAB, frozen.require, frozen.sha
DIRECTORY = LAB / 'experiments/LONG32KSUMMARYEPISODE2'
RUN = DIRECTORY / 'base/attempt_01_seed_2026100302'
require(frozen.freeze.__code__.co_consts.count('LONG32KSUMMARYEPISODE1') == 1
    and frozen.freeze.__code__.co_consts.count(64) == 1, 'Frozen episode binding constants changed')
_scope = {**frozen.__dict__, **globals()}
freeze = FunctionType(frozen.freeze.__code__.replace(co_consts=tuple(
    'LONG32KSUMMARYEPISODE2' if value == 'LONG32KSUMMARYEPISODE1' else
    128 if value == 64 else value for value in frozen.freeze.__code__.co_consts)), _scope)
_scope['freeze'] = freeze
validate = FunctionType(frozen.validate.__code__, _scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
