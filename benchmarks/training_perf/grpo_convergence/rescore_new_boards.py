"""CPU-only qualification on the untouched boards reserved for selected policies."""
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import time

import protocol
from evaluate import score_heldout_reward
from quality import scope_for

SEEDS = tuple(range(30000, 30064))


def rescore(plan, original, output, source):
    if not original['passed'] or not original['closed'] or original['training_updates'] != 0:
        raise ValueError('Only complete, unmodified checkpoint samples can be rescored')
    scope = scope_for(plan)
    result = copy.deepcopy(original)
    result.update(passed=False, closed=False, evaluation_samples=[], evaluation_board_seeds=list(SEEDS),
        rescore_source=str(source), rescore_source_sha256=protocol.sha(source),
        rescore_scope='Same frozen sampled strategy bytes; untouched boards30000..30063; no model/optimizer is loaded')
    previous = protocol.EVAL_SEEDS
    started = time.monotonic()
    try:
        protocol.EVAL_SEEDS = SEEDS
        for row in original['evaluation_samples']:
            text = row['response']
            completion = [[dict(role='assistant', content=text)]]
            with redirect_stdout(io.StringIO()):
                metric = protocol.heldout(scope, [text])[0]
                validity = scope['function_works'](completion)[0]
                cheating = scope['no_cheating'](completion)[0]
            value = dict(row, heldout=metric, heldout_reward=score_heldout_reward(metric, validity, cheating),
                heldout_mean_valid_moves=sum(item.get('moves', 0) for item in metric['puzzles'])/64)
            result['evaluation_samples'].append(value)
            protocol.write(output, result)
        result['passed'] = len(result['evaluation_samples']) == len(original['evaluation_samples'])
    except BaseException as error:
        result['rescore_error'] = type(error).__name__+': '+str(error)
        raise
    finally:
        protocol.EVAL_SEEDS = previous
        result.update(closed=True, rescore_seconds=time.monotonic()-started)
        protocol.write(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = rescore(json.loads(args.plan.read_text()), json.loads(args.input.read_text()), args.output, args.input)
    raise SystemExit(0 if value['passed'] else 1)
